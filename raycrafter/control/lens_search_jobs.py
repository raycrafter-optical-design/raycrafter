"""The lens searches of the search window (#593), each run in a worker process.

``joined_searches`` gives the window (``raycrafter.gui.search_window``) what it can offer: one
``WorkerSearch`` for each search that has an adapter (``core.search_adapter``). They share one
``LensSearchJobs``, so that one process, which takes seconds to load the optics, can stand by for
whichever is chosen. The agents' own jobs (``tube_lens_jobs``,
``collection_search_jobs``) are separate. No Qt, no MCP library.
"""

from __future__ import annotations

import copy
import tempfile
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from raycrafter.control.background_jobs import BackgroundJobs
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
from raycrafter.core.build_fingerprint import MadeWith
from raycrafter.core.design_fingerprint import design_fingerprint
from raycrafter.core.named_designs import NamedDesign
from raycrafter.core.scanners import has_scanners
from raycrafter.core.search_curve import finer
from raycrafter.core.search_form import SearchForm
from raycrafter.core.search_report import (
    Curve,
    CurvePoint,
    Measure,
    ReportedDesign,
    SearchProgress,
    SearchReport,
    design_from_plain,
    progress_from_plain,
    report_from_plain,
)
from raycrafter.core.state import OpticalState, state_from_dict, state_to_dict

LOADING = "loading the optics takes some seconds"
SOONEST_GUESS = 0.05  # of the time that must have gone before the rest of it can be guessed
CANCELLED = "it was cancelled"


class LensSearchJobs(BackgroundJobs):
    """Starts, follows and stops the window's searches. Thread-safe."""

    def __init__(self) -> None:
        super().__init__(
            "raycrafter.control.lens_search_worker",
            "lens search",
            "lens searches",
            "the search window",
            "the search window",
        )
        self._stop_folder = tempfile.TemporaryDirectory(prefix="raycrafter_lens_search_")
        self._stop_files: dict[str, Path] = {}  # by job; a search ends once its file exists

    def start(self, key: str, values: Mapping[str, Any], bench: dict | None = None) -> str:
        """Start the search of that form's key with its form's values, and return its job id.
        ``bench`` is the design for a search that begins with it, as ``state_to_dict`` has it.

        Raises
        ------
        ValueError
            If ``background_jobs.MAX_RUNNING_JOBS`` are running already.
        """
        stop_file = Path(self._stop_folder.name) / uuid.uuid4().hex
        asked: dict[str, Any] = {"search": key, "values": dict(values), "stop_file": str(stop_file)}
        if bench is not None:
            asked["bench"] = bench
        job_id = self.start_job(asked, {})
        self._stop_files[job_id] = stop_file
        return job_id

    def start_curve(self, bench: dict, largest: float) -> str:
        """Start to work out a design's curve up to that angle, and return its job id. Raises
        ValueError as ``start``."""
        return self.start_job({"curve_of": bench, "largest": largest}, {})

    def start_judge(
        self, search: str, values: Mapping[str, Any], own: dict, bench: dict | None, built: bool
    ) -> str:
        """Start to judge a bench of the user's as the designs of that search, and return its job
        id. ``values`` and ``bench`` are what the search was started with; ``built`` is False if its
        designs were not judged as built. Raises ValueError as ``start``."""
        asked = {"judge": own, "search": search, "values": dict(values), "in_practice": built}
        return self.start_job(asked if bench is None else {**asked, "bench": bench}, {})

    def cancel(self, job_id: str) -> dict:
        """As ``BackgroundJobs.cancel``; the process ends with its search, so another stands by."""
        status = super().cancel(job_id)
        if self._keeps_ready:
            self.keep_ready()
        return status

    def finish_early(self, job_id: str) -> None:
        """Have a running search end soon with the best designs so far: its ``result`` follows."""
        self._stop_files[job_id].touch()


class WorkerRun:
    """A search under way (``search_report.RunningSearch``)."""

    def __init__(self, search: WorkerSearch, job_id: str, values: Mapping[str, Any]) -> None:
        # A copy to have the designs, so that those of the search before stay what they are
        self.search, self.jobs, self.job_id = copy.copy(search), search.jobs, job_id
        self.made_with: MadeWith | None = None
        self.values = dict(values)
        # The last news of how far it is and of the best design, and what each was read as
        self._told: dict | None = None
        self._told_best: dict | None = None
        self._progress = SearchProgress(0.0, (), 0, LOADING)
        self._best: ReportedDesign | None = None
        self._measure: Measure | None = None

    def progress(self) -> SearchProgress:
        """How far it is."""
        news = self.jobs.news(self.job_id)
        told, best = news.get("search"), news.get("best")
        if told is not None and told is not self._told:
            self._told, self._progress = told, progress_from_plain(told)
        if best is not None and best is not self._told_best:  # a drawing takes longer to read
            read = progress_from_plain(best)
            self._told_best, self._best, self._measure = best, read.best, read.measure
        return replace(
            self._progress,
            seconds_left=self._seconds_left(),
            best=self._best,
            measure=self._measure,
        )

    def _seconds_left(self) -> float | None:
        fraction = self._progress.fraction
        if fraction < SOONEST_GUESS:
            return None
        elapsed_s = self.jobs.status(self.job_id)["elapsed_s"]
        return elapsed_s * (1.0 - fraction) / fraction

    def finish_now(self) -> None:
        """End it soon, with the best designs so far."""
        self.jobs.finish_early(self.job_id)

    def cancel(self) -> None:
        """End it at once, with nothing, and its process with it."""
        self.jobs.cancel(self.job_id)

    def report(self) -> SearchReport | None:
        """The result; None while it runs.

        Raises
        ------
        RuntimeError
            If the search failed, with the reason in words for the user.
        """
        status = self.jobs.status(self.job_id)
        if status["state"] == "running":
            return None
        if status["state"] != "done":
            raise RuntimeError(status.get("error") or CANCELLED)
        result = self.jobs.result(self.job_id)
        self.search.take_designs(result["benches"], self.values, result["versions"])
        self.made_with = MadeWith(**result["made_with"]) if "made_with" in result else None
        return report_from_plain(result["report"])


class WorkerCurve:
    """A design's finer curve under way (``search_report.RunningCurve``)."""

    def __init__(self, jobs: LensSearchJobs, job_id: str, known: Curve) -> None:
        self.jobs, self.job_id, self.known = jobs, job_id, known

    def curve(self) -> Curve | None:
        """The curve; None while it is worked out.

        Raises
        ------
        RuntimeError
            If it cannot be worked out, with the reason.
        """
        status = self.jobs.status(self.job_id)
        if status["state"] == "running":
            return None
        if status["state"] != "done":
            raise RuntimeError(status.get("error") or CANCELLED)
        told: Any = self.jobs.result(self.job_id)  # a list, as the worker sent it
        points = [CurvePoint(**point) for point in told]
        return finer(self.known, points)


@dataclass(frozen=True)
class JudgedDesign:
    """A design of the user's own as the worker sent it: how the window shows it, and its benches as
    ``state_to_dict`` data."""

    design: ReportedDesign
    bench: dict
    versions: list[dict]


class WorkerJudge:
    """A design of the user's own being judged (``search_report.RunningJudge``)."""

    def __init__(self, jobs: LensSearchJobs, job_id: str) -> None:
        self.jobs, self.job_id = jobs, job_id

    def fraction(self) -> float:
        """How much of it is done, 0 to 1."""
        return float(self.jobs.status(self.job_id)["progress_percent"]) / 100.0

    def cancel(self) -> None:
        """End it at once, with nothing."""
        self.jobs.cancel(self.job_id)

    def result(self) -> JudgedDesign | None:
        """The design; None while it is judged.

        Raises
        ------
        RuntimeError
            If it cannot be judged, with the reason in words for the user.
        """
        status = self.jobs.status(self.job_id)
        if status["state"] == "running":
            return None
        if status["state"] != "done":
            raise RuntimeError(status.get("error") or CANCELLED)
        told = self.jobs.result(self.job_id)
        return JudgedDesign(design_from_plain(told["design"]), told["bench"], told["versions"])


def _judged_as_then(bench: dict) -> dict:
    """A saved bench, which a search made before there was a choice (#646) judged on a flat plane; with
    scan mirrors it would now be judged without its field curvature by itself."""
    return (
        bench if "ignore_field_curvature" in bench else {**bench, "ignore_field_curvature": False}
    )


class WorkerSearch:
    """One kind of search (``search_report.Search``)."""

    def __init__(self, form: SearchForm, jobs: LensSearchJobs) -> None:
        self.form, self.jobs = form, jobs
        # Of the last report, by design, as ``state_to_dict`` data: what the search judged, and
        # what goes on the user's bench where that is another (``core.found_on_bench``)
        self.benches: dict[str, dict] = {}
        self.kept: dict[str, list[dict]] = {}
        self.own_keys: list[str] = []  # those of them that are the user's (``add_own``)
        self.bench_then: OpticalState | None = None  # of a saved search: what it started with

    def form_to_start(self) -> SearchForm:
        """The form as it is to be shown for the first time (``Search.form_to_start``)."""
        return self.form

    def start(self, values: Mapping[str, Any]) -> WorkerRun:
        """Start to search with these values of the form.

        Raises
        ------
        ValueError
            If too many searches run already.
        """
        return WorkerRun(self, self.jobs.start(self.form.key, values), values)

    def take_designs(
        self,
        benches: dict[str, dict],
        values: Mapping[str, Any],
        versions: dict[str, list[dict]] | None = None,
    ) -> None:
        """Keep the designs of a search that has ended; ``values`` are those it was started with."""
        self.benches, self.kept, self.own_keys = dict(benches), dict(versions or {}), []

    def judge(
        self,
        own: OpticalState,
        values: Mapping[str, Any],
        bench: Mapping[str, Any] | None,
        is_built: bool,
    ) -> WorkerJudge:
        """Start to judge a design of the user's own as those of a search that has ended.

        Parameters
        ----------
        own : OpticalState
        values : dict
            What that search was started with.
        bench : dict or None
            The bench it began with, ``state_to_dict`` data; None if it began with none.
        is_built : bool
            True if its designs were judged as built.

        Raises
        ------
        ValueError
            If too many searches run already.
        """
        plain = None if bench is None else dict(bench)
        key = self.form.key
        return WorkerJudge(
            self.jobs, self.jobs.start_judge(key, values, state_to_dict(own), plain, is_built)
        )

    def add_own(self, key: str, judged: JudgedDesign, bench: Mapping[str, Any] | None) -> None:
        """Keep a design that was judged, with those found, under this key; ``bench`` is what the
        search began with."""
        self.benches[key] = judged.bench
        if judged.versions:
            self.kept[key] = judged.versions
        self.own_keys.append(key)
        if self.bench_then is None and bench is not None:
            # Once the user's own design is on the bench, those found can still be opened
            self.bench_then = state_from_dict(dict(bench))

    def starting_bench(self, _values: Mapping[str, Any]) -> OpticalState | None:
        """The design on the bench now, if a search with these values begins with it."""
        return None

    def designs_as_plain(self) -> dict[str, Any]:
        """The designs as plain data, to be saved; ``with_designs`` takes them."""
        return {"benches": self.benches, "versions": self.kept, "own": self.own_keys}

    def with_designs(
        self, plain: Mapping[str, Any], values: Mapping[str, Any], bench: OpticalState | None
    ) -> WorkerSearch:
        """This search with the designs of one that was saved: ``values`` and the bench are those it
        was started with.

        Raises
        ------
        ValueError, TypeError, KeyError
            If they cannot be read, as those of another version may be.
        """
        found = copy.copy(self)
        found.bench_then = bench
        benches = {key: _judged_as_then(bench) for key, bench in plain["benches"].items()}
        versions = {
            key: [{**each, "state": _judged_as_then(each["state"])} for each in kept]
            for key, kept in plain["versions"].items()
        }
        found.take_designs(benches, values, versions)
        found.own_keys = list(plain.get("own", ()))  # none in what was saved before #609
        for key in found.benches:  # now, rather than when one is opened
            WorkerSearch.design(found, key)
            found.versions(key)
        return found

    def curve(self, design: ReportedDesign) -> WorkerCurve:
        """Start to work out what lies between the points of a design's curve.

        Raises
        ------
        ValueError
            If too many searches run already.
        """
        assert design.curve is not None
        largest = design.curve.points[-1].at
        job_id = self.jobs.start_curve(self.benches[design.key], largest)
        return WorkerCurve(self.jobs, job_id, design.curve)

    def design(self, key: str) -> OpticalState:
        """The design of that key in the last report, as a bench to open."""
        versions = self.kept.get(key)
        return state_from_dict(versions[0]["state"] if versions else self.benches[key])

    def judged(self, key: str) -> OpticalState:
        """That design as the search judged it, which the bench to open may not be: of a relay it has the ideal
        lens that every figure is for, not the objective."""
        return state_from_dict(self.benches[key])

    def versions(self, key: str) -> list[NamedDesign]:
        """That design's versions, the one to open first, named after the design too; empty if it
        has only the one."""
        return [
            NamedDesign(f"{v['name']} ({key})", v["note"], state_from_dict(v["state"]))
            for v in self.kept.get(key, [])
        ]


class BetterLensSearch(WorkerSearch):
    """The search for a better lens in the place of one lens of the design on the bench.

    Parameters
    ----------
    now : callable
        Gives the bench as it is by then.
    element_index : int
        The lens to start with; the form has them all.
    jobs : LensSearchJobs

    Raises
    ------
    ValueError
        If that lens cannot be swapped, with the reason.
    """

    def __init__(
        self, now: Callable[[], OpticalState], element_index: int, jobs: LensSearchJobs
    ) -> None:
        super().__init__(lens_swap_adapter.joined_form(now(), element_index), jobs)
        self.now = now
        self.design_asked = design_fingerprint(now())  # what the form was made for
        self.swapped = element_index  # the lens that ``benches`` are about

    def starting_bench(self, _values: Mapping[str, Any]) -> OpticalState | None:
        """The design on the bench now."""
        return self.now()

    def _known(self) -> set[str]:
        """The fingerprints of the bench it was started with, and of each of its designs."""
        found = (bench for key, bench in self.benches.items() if key not in self.own_keys)
        designs = map(state_from_dict, found)
        return {self.design_asked, *map(design_fingerprint, designs)}

    @property
    def is_bench_changed(self) -> bool:
        """True if what is on the bench is neither of these."""
        return design_fingerprint(self.now()) not in self._known()

    def start(self, values: Mapping[str, Any]) -> WorkerRun:
        """As ``WorkerSearch.start``; also ValueError if the bench is no longer the form's."""
        bench = self.now()
        if design_fingerprint(bench) != self.design_asked:
            raise ValueError(lens_swap_adapter.CHANGED_BEFORE)
        job_id = self.jobs.start(self.form.key, values, state_to_dict(bench))
        return WorkerRun(self, job_id, values)

    def take_designs(
        self,
        benches: dict[str, dict],
        values: Mapping[str, Any],
        versions: dict[str, list[dict]] | None = None,
    ) -> None:
        """As ``WorkerSearch.take_designs``, and which lens they are about: another search may be
        started and cancelled before one of them is opened."""
        super().take_designs(benches, values, versions)
        self.swapped = values["lens"]

    def design(self, key: str) -> OpticalState:
        """The bench as it is now with the lens of that design, and its gaps; of a saved search
        whose bench is no longer there, the bench as it was then. The user's own as it was judged.

        Raises
        ------
        ValueError
            If the bench has changed since a search that was not saved, other than to one of its
            designs.
        """
        found, now = super().design(key), self.now()
        if key in self.own_keys:
            return found
        if self.bench_then is not None and self.is_bench_changed:
            now = self.bench_then
        return lens_swap_adapter.swapped_bench(now, self._known(), found, self.swapped)


class TubeSearch(WorkerSearch):
    """The search for a tube lens, whose form starts on a lens for scanning where a mirror scans on
    the bench, which ``now`` gives as it is by then (#646)."""

    def __init__(self, now: Callable[[], OpticalState], jobs: LensSearchJobs) -> None:
        self.now = now
        super().__init__(tube_lens_adapter.joined_form(), jobs)
        self._for_scanning = tube_lens_adapter.joined_form(for_scanning=True)

    def form_to_start(self) -> SearchForm:
        """The form as it is to be shown for the first time."""
        return self._for_scanning if has_scanners(self.now()) else self.form


class PhantomSearch(WorkerSearch):
    """The search for the lenses that bring the light of a tissue phantom to a detector, or into a
    light guide, from the objective on the bench, which ``now`` gives as it is by then."""

    def __init__(
        self, now: Callable[[], OpticalState], jobs: LensSearchJobs, into_guide: bool = False
    ) -> None:
        form_of = (
            collection_adapter.joined_into_guide_form
            if into_guide
            else collection_adapter.joined_phantom_form
        )
        super().__init__(form_of(now), jobs)
        self.now = now

    def starting_bench(self, values: Mapping[str, Any]) -> OpticalState:
        """The design on the bench now."""
        return self.now()

    def start(self, values: Mapping[str, Any]) -> WorkerRun:
        """As ``WorkerSearch.start``, with the bench."""
        job_id = self.jobs.start(self.form.key, values, state_to_dict(self.now()))
        return WorkerRun(self, job_id, values)


def joined_searches(jobs: LensSearchJobs, now: Callable[[], OpticalState]) -> list[WorkerSearch]:
    """Every search that can be used in the window, in the order of its first page. ``now`` gives
    the bench as it is by then."""
    joined = (
        scan_lens_adapter.joined_form(),
        expander_adapter.joined_form(),
        scan_relay_adapter.joined_form(),
        scan_relay_adapter.joined_form(to_mirror=True),
    )
    searches = [TubeSearch(now, jobs), *(WorkerSearch(form, jobs) for form in joined)]
    of_guide = WorkerSearch(collection_adapter.joined_form(), jobs)
    of_phantom = [PhantomSearch(now, jobs), PhantomSearch(now, jobs, into_guide=True)]
    of_source = [
        WorkerSearch(form, jobs)
        for form in (collimator_adapter.joined_form(), imaging_adapter.joined_form())
    ]
    return [*searches, *of_phantom, of_guide, *of_source]
