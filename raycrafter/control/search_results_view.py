"""What an agent is told about the searches for lenses that a user has open (#608).

The window (``raycrafter.gui.open_searches``) and the MCP server's background jobs (``of_jobs``) each
give a ``SearchSnapshot``: the searches that have finished, with what each was asked and what it
found, those under way, and one that failed. ``DesignTools.get_open_search_results`` turns it into
the answer with ``describe_open_searches``. Nothing is computed: the answer is a copy of what was
kept, without the drawings, and short enough for an agent to read: only the designs that matter
most, or that are asked for, are given in full (``plain_report``). The searches of earlier sessions,
which are on the disk (``core.saved_searches``), are named only if they are asked for, and one is
read only if it is chosen. No Qt, no MCP library.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from typing import Any

from raycrafter.control.background_jobs import BackgroundJobs
from raycrafter.core.build_fingerprint import made_with_now
from raycrafter.core.design_fingerprint import design_fingerprint
from raycrafter.core.saved_searches import (
    CANNOT_BE_READ,
    SavedSearch,
    read_result,
    saved_searches,
)
from raycrafter.core.search_report import (
    ReportedDesign,
    SearchProgress,
    SearchReport,
    progress_to_plain,
    report_from_plain,
    report_to_plain,
)
from raycrafter.core.state import OpticalState, state_from_dict

WINDOW = "window"
PAST = "past search"
NOTHING_YET = (
    "No search for lenses has finished in this session. The user starts one in the window with "
    "Optimise > A new design or Optimise > Gaps; include_past=true lists those "
    "saved in earlier sessions; or start one yourself with a start_..._search tool (then the "
    "result is yours, not the user's)."
)
NOT_FINISHED = "No search has finished yet: one is under way (see running). Ask again when it is."
FAILED = "The last search failed, so there is no result (see failed)."
NONE_OF_THAT = (
    "No search {search!r} has finished in this session, or its form was opened anew for the bench "
    "as it is now. Give the search or the id of one under available; include_past=true lists the "
    "saved ones too."
)
STALE_REASON = (
    "The bench has changed since this search was started, and is not one of its designs either: "
    "its figures are about the bench as it was then."
)
STALE_JOB_REASON = (
    "The design has changed since this search was started, perhaps to what it found: its figures are "
    "about the design as it was then."
)
NOT_FOR_AGENTS = (
    "drawing",
    "lengths",
    "builds",
    "builds_set",
    "builds_unset",
)  # of a design: they are for the figures
ALL = "all"  # instead of the keys of designs: every one in full, and what was searched
# What a design that is not given in full has, and how many of its facts, as beside its drawing
IN_BRIEF = (
    *("key", "title", "name", "value", "low", "high", "in_builds"),
    *("tie_group", "doubt", "warning"),
)
FACTS_IN_BRIEF = 6
LEFT_OUT = (
    "In brief only: {keys}. Their parts with the gaps and which way round each lens is, their other "
    "figures, what to adjust and the notes of those found are left out: give their keys as designs "
    "for these. "
)
LEFT_OUT_OF_ALL = (
    'What was searched and what was not is left out: designs=["all"] gives that, and every design in '
    "full. "
)
CURVES_LEFT_OUT = "Curves: include_curves=true. Drawings are only in the window."
LONGEST_JOB_REPORT = 12_000  # characters of JSON; a longer one is given in brief
LONGEST_JOB_TEXT = 300
FEW_NUMBERS = 3  # such as the Strehl ratio on the axis, half way and at the edge
AS_BUILT = "as_built"  # what a design is ranked by, in a dict of its own
JOB_LEFT_OUT = (
    "This is in brief: of each design only its main figures, and long texts and lists are left out "
    '({names}). designs=["all"] gives everything, as the search\'s own ..._result tool does with '
    "this job_id."
)
SIGNIFICANT_DIGITS = 6


@dataclass(frozen=True)
class FinishedSearch:
    """A search that has ended, and what it was started with.

    Attributes
    ----------
    search, name : str
        The key and the name of its form, or what the background job is.
    asked : str
        What was asked for, in one line; may be empty.
    values : dict
        What it was started with. The form may have been changed since.
    finished_at : str
        ISO 8601, local time.
    source : str
        ``WINDOW``, ``PAST`` (from the disk) or "background job <id>".
    report : SearchReport or dict
        What it found; a dict is passed on as it is.
    design_count : int
    stopped : bool
        True if it was ended early.
    stale : bool or None
        True if it began with the bench, which is another now; None if it does not depend on it, or
        if that is not known before the file is read.
    stale_reason : str
        What to say if it is.
    on_screen : bool
        True if the user is looking at it.
    selected_design : str or None
        The key of the design that is selected there.
    marks : tuple of str
        Of one from the disk: why a new search might find something else.
    key : str
        What to ask for it by, where ``search`` is not enough.
    """

    search: str
    name: str
    asked: str
    values: Mapping[str, Any]
    finished_at: str
    source: str
    report: SearchReport | Mapping[str, Any]
    design_count: int
    stopped: bool
    stale: bool | None = None
    stale_reason: str = STALE_REASON
    on_screen: bool = False
    selected_design: str | None = None
    marks: tuple[str, ...] = ()
    key: str = ""


@dataclass(frozen=True)
class RunningNow:
    """A search under way; ``progress`` as ``SearchProgress`` or as a job's status."""

    search: str
    name: str
    asked: str
    values: Mapping[str, Any]
    progress: SearchProgress | Mapping[str, Any]


@dataclass(frozen=True)
class FailedSearch:
    """A search that failed, with nothing begun since."""

    search: str
    name: str
    asked: str
    values: Mapping[str, Any]
    failed_at: str
    message: str


@dataclass(frozen=True)
class SearchSnapshot:
    """What a front end holds. The first of ``finished`` is what is given if none is asked for."""

    finished: tuple[FinishedSearch, ...] = ()
    running: tuple[RunningNow, ...] = ()
    failed: tuple[FailedSearch, ...] = field(default=())


# How a ``DesignTools`` finds out what its front end holds.
SearchSource = Callable[[], SearchSnapshot]


def in_order(finished: Iterable[FinishedSearch]) -> tuple[FinishedSearch, ...]:
    """What the user is looking at first, then the newest."""
    newest = sorted(finished, key=lambda each: each.finished_at, reverse=True)
    return tuple(sorted(newest, key=lambda each: not each.on_screen))


def at_time(seconds: float) -> str:
    """Seconds since 1970 as ISO 8601, local time."""
    return datetime.fromtimestamp(seconds).isoformat(timespec="seconds")


def is_another_bench(
    then: Mapping[str, Any] | None, designs: Mapping[str, Any], now: OpticalState
) -> bool | None:
    """True if the bench is neither the one that a search began with nor one of its designs; None
    for a search that did not begin with it.

    Parameters
    ----------
    then : dict or None
        The bench it began with, ``state_to_dict`` data.
    designs : dict
        ``Search.designs_as_plain``: the designs, and the versions that are opened of them.
    now : OpticalState
    """
    if then is None:
        return None

    def light(state: OpticalState) -> tuple:  # the phantom sends light, but bends none
        return design_fingerprint(state), state.tissue_phantom, state.emitter

    known = [
        then,
        *designs.get("benches", {}).values(),
        *(one["state"] for each in designs.get("versions", {}).values() for one in each),
    ]
    here = light(now)
    return all(light(state_from_dict(dict(each))) != here for each in known)


def describe_open_searches(
    snapshot: SearchSnapshot,
    now: OpticalState,
    search: str | None = None,
    include_curves: bool = False,
    include_past: bool = False,
    designs: Collection[str] | None = None,
) -> dict:
    """The answer of ``get_open_search_results``.

    Parameters
    ----------
    snapshot : SearchSnapshot
        What the front end holds.
    now : OpticalState
        The bench, to say of a past search whether it was about another.
    search : str, optional
        Which one's result to give: the ``search`` or the ``id`` of an entry of ``available``. By
        default what the user is looking at, or else the newest.
    include_curves : bool
        True to give the curve too of each design that is given in full.
    include_past : bool
        True to list also the searches saved on the disk.
    designs : collection of str, optional
        The keys of the designs to give in full, or ``ALL``. By default the first one, and the one
        that is selected on the screen.

    Returns
    -------
    dict
        See ``get_open_search_results``. It is valid JSON.

    Raises
    ------
    ValueError
        If the past search that was chosen cannot be read, in words for the user, or it has no
        design of one of those keys.
    """
    finished = list(snapshot.finished)
    chosen = _find(finished, search) if search else next(iter(finished), None)
    past: list[SavedSearch] = []
    if include_past or (search and chosen is None):
        shown = {each.key for each in finished if each.key}
        past = [saved for saved in saved_searches() if _past_key(saved) not in shown]
    if search and chosen is None:
        saved = next((each for each in past if _past_key(each) == search), None)
        chosen = None if saved is None else _read(saved, now)
    available = [_entry(each) for each in finished]
    if include_past:
        available += [_past_entry(saved) for saved in past]
    answer: dict[str, Any] = {
        "results_open": chosen is not None,
        "running": [_running(each) for each in snapshot.running],
        "failed": [asdict(each) for each in snapshot.failed],
        "available": available,
    }
    if chosen is None:
        answer["message"] = _why_none(snapshot, search)
    else:
        report = chosen.report
        answer |= _entry(chosen)
        answer |= {
            "stale_reason": chosen.stale_reason if chosen.stale else None,
            "values": dict(chosen.values),
            "selected_design": chosen.selected_design,
            "report": plain_report(report, include_curves, designs, chosen.selected_design)
            if isinstance(report, SearchReport)
            else _job_report(report, designs),
        }
    return _valid_json(answer)


def _find(finished: list[FinishedSearch], search: str) -> FinishedSearch | None:
    """The newest of that kind, or the one of that id."""
    alike = [each for each in finished if search in (each.search, each.key)]
    return max(alike, key=lambda each: each.finished_at) if alike else None


def _why_none(snapshot: SearchSnapshot, search: str | None) -> str:
    if search and any(each.search == search for each in snapshot.running):
        return NOT_FINISHED
    if search and any(each.search == search for each in snapshot.failed):
        return FAILED
    if search:
        return NONE_OF_THAT.format(search=search)
    if snapshot.running:
        return NOT_FINISHED
    return FAILED if snapshot.failed else NOTHING_YET


def _entry(each: FinishedSearch) -> dict:
    """What ``available`` has of a search."""
    return {
        "search": each.search,
        "id": each.key or each.search,
        "name": each.name,
        "asked": each.asked,
        "finished_at": each.finished_at,
        "source": each.source,
        "on_screen": each.on_screen,
        "design_count": each.design_count,
        "stopped": each.stopped,
        "stale": each.stale,
        "marks": list(each.marks),
    }


# ---------------------------------------------------------------- those on the disk


def _past_key(saved: SavedSearch) -> str:
    """The name of its file, without the ending."""
    return "" if saved.file is None else saved.file.name.partition(".")[0]


def of_saved(
    saved: SavedSearch, report: SearchReport | Mapping[str, Any], stale: bool | None = None
) -> FinishedSearch:
    """A search that was read from the disk."""
    return FinishedSearch(
        search=saved.search,
        name=saved.name,
        asked=saved.asked,
        values=saved.values,
        finished_at=at_time(saved.saved_at),
        source=PAST,
        report=report,
        design_count=saved.designs,
        stopped=saved.is_stopped,
        stale=stale,
        marks=tuple(saved.marks(made_with_now())),
        key=_past_key(saved),
    )


def _past_entry(saved: SavedSearch) -> dict:
    return _entry(of_saved(saved, {}))


def _read(saved: SavedSearch, now: OpticalState) -> FinishedSearch:
    result = read_result(saved)
    try:
        report = report_from_plain(result["report"])
        stale = is_another_bench(result["bench"], result["designs"], now)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as problem:
        # Another version may have written what this one does not know
        raise ValueError(CANNOT_BE_READ) from problem
    return of_saved(saved, report, stale)


# ---------------------------------------------------------------- the MCP server's own


def of_jobs(kinds: Iterable[BackgroundJobs], now: OpticalState) -> SearchSnapshot:
    """The newest finished search of each kind of background job, and those under way: for an MCP
    server with no window, whose design is ``now``."""
    finished, running, failed = [], [], []
    for jobs in kinds:
        kept = jobs.kept_jobs()
        asked = {job.job_id: job.asked.get("request", job.asked) for job in kept}
        done = [job for job in kept if job.state == "done"]
        name = f"{jobs.what[0].upper()}{jobs.what[1:]}"
        if done:
            job = max(done, key=lambda each: each.finished or 0.0)
            found = jobs.result(job.job_id)
            designs = found.get("designs")
            finished.append(
                FinishedSearch(
                    search=jobs.what,
                    name=name,
                    asked="",
                    values=asked[job.job_id],
                    finished_at=job.finished_at,
                    source=f"background job {job.job_id}",
                    report=found,
                    design_count=len(designs)
                    if designs is not None
                    else int(bool(found.get("improved"))),
                    stopped=bool(found.get("stopped")),
                    stale=is_another_bench(job.design or None, {}, now),
                    stale_reason=STALE_JOB_REASON,
                    key=job.job_id,
                )
            )
        running += [
            RunningNow(jobs.what, name, "", asked[job.job_id], jobs.status(job.job_id))
            for job in kept
            if job.state == "running"
        ]
        if kept and kept[-1].state == "failed":
            job = kept[-1]
            values, why = asked[job.job_id], job.error or ""
            failed.append(FailedSearch(jobs.what, name, "", values, job.finished_at, why))
    return SearchSnapshot(in_order(finished), tuple(running), tuple(failed))


# ---------------------------------------------------------------- as plain data


def plain_report(
    report: SearchReport,
    include_curves: bool = False,
    designs: Collection[str] | None = None,
    selected: str | None = None,
) -> dict:
    """A report as plain data without the drawings. ``designs`` are given in full (by default the first
    and the ``selected`` one), the others in brief, and ``not_in_this_answer`` says what that leaves
    out. A note that every design has is given once."""
    keys = [each.key for each in report.everything]
    if designs is None:
        in_full = {*keys[:1], *([selected] if selected in keys else [])}
    else:
        in_full = set(keys) if ALL in designs else set(designs)
    if unknown := sorted(in_full - set(keys)):
        raise ValueError(
            f"This result has no design {', '.join(map(repr, unknown))}. Its designs: "
            f"{', '.join(map(repr, keys))}."
        )
    whole = not report.designs or (designs is not None and ALL in designs)
    of_every: list[str] = []
    if len(report.designs) > 1:
        others = [set(each.notes) for each in report.designs[1:]]
        of_every = [
            note for note in report.designs[0].notes if all(note in each for each in others)
        ]

    def bare(design: ReportedDesign) -> ReportedDesign:  # first: a drawing takes long to write
        curve = design.curve if include_curves else None
        notes = tuple(note for note in design.notes if note not in of_every)
        uses = tuple(replace(each, builds=(), points=()) for each in design.uses)
        return replace(design, drawing=None, lengths=(), curve=curve, notes=notes, uses=uses)  # type: ignore[arg-type]

    def given(some: Iterable[tuple[dict, ReportedDesign]]) -> list[dict]:
        return [
            _plain_design(plain, design, include_curves)
            if design.key in in_full
            else _in_brief(bare(design))
            for plain, design in some
        ]

    plain: dict = report_to_plain(
        replace(
            report,
            designs=tuple(map(bare, report.designs)),
            beside=tuple(map(bare, report.beside)),
            own=tuple(map(bare, report.own)),
        )
    )
    plain["notes_of_every_design"] = of_every
    plain["designs"] = given(zip(plain["designs"], report.designs, strict=True))
    plain["beside"] = given(zip(plain["beside"], report.beside, strict=True))
    plain["own"] = given(zip(plain["own"], report.own, strict=True))
    plain["try_instead"] = [
        {"value": value, "advice": advice} for value, advice in report.try_instead
    ]
    left_out = ""
    if brief := [key for key in keys if key not in in_full]:
        left_out += LEFT_OUT.format(keys=", ".join(brief))
    if not whole:
        del plain["searched"], plain["left_out"]
        left_out += LEFT_OUT_OF_ALL
    plain["not_in_this_answer"] = left_out + ("" if include_curves else CURVES_LEFT_OUT)
    return plain


def _in_brief(design: ReportedDesign) -> dict:
    """What a list shows of a design, and the notes of one to compare with, which are to be passed on."""
    return {
        **{name: getattr(design, name) for name in IN_BRIEF},
        "places": {where: value for where, value in design.places},
        "facts": {fact.name: fact.value for fact in design.facts[:FACTS_IN_BRIEF]},
        **({"new_lens": design.swapped.part_number} if design.swapped else {}),
        **({} if design.tie_group else {"notes": list(design.notes)}),
    }


def _job_report(report: Mapping[str, Any], designs: Collection[str] | None) -> dict:
    """What a background job found; in brief if it is long, unless all of it is asked for."""
    if designs is not None and ALL not in designs:
        raise ValueError(
            'The designs of a background job have no keys here: designs=["all"] gives everything.'
        )
    whole = _valid_json(report)
    if designs is not None or len(json.dumps(whole)) <= LONGEST_JOB_REPORT:
        return whole
    left_out: dict[str, None] = {}

    def is_brief(value: Any, in_design: bool) -> bool:
        if isinstance(value, (list, dict)) and in_design:
            few = isinstance(value, list) and len(value) <= FEW_NUMBERS
            return few and not any(isinstance(one, (str, list, dict)) for one in value)
        return len(json.dumps(value)) <= LONGEST_JOB_TEXT

    def in_brief(plain: Mapping[str, Any], in_design: bool) -> dict:
        kept: dict[str, Any] = {}
        for name, value in plain.items():
            if in_design and value in (None, "", []):
                continue
            if isinstance(value, dict) and (name == AS_BUILT or "parts" in value):
                kept[name] = in_brief(value, True)
            elif isinstance(value, list) and value and all(isinstance(one, dict) for one in value):
                if in_design:
                    left_out[name] = None
                else:
                    kept[name] = [in_brief(one, True) for one in value]
            elif is_brief(value, in_design):
                kept[name] = value
            else:
                left_out[name] = None
        return kept

    return {
        **in_brief(whole, False),
        "not_in_this_answer": JOB_LEFT_OUT.format(names=", ".join(left_out)),
    }


def _plain_design(plain: dict, design: ReportedDesign, include_curves: bool) -> dict:
    """A design of ``report_to_plain`` as an agent reads it."""
    left_out = NOT_FOR_AGENTS if include_curves else (*NOT_FOR_AGENTS, "curve")
    kept = {name: value for name, value in plain.items() if name not in left_out}
    for part in kept["parts"]:
        if not part["is_new"]:  # only where one lens was exchanged for another
            del part["is_new"]
    kept["places"] = [{"where": where, "value": value} for where, value in design.places]
    return {"key": design.key, "title": design.title, "name": design.name, **kept}


def _running(each: RunningNow) -> dict:
    """How far a search is; ``best`` is its best design so far."""
    answer = {
        "search": each.search,
        "name": each.name,
        "asked": each.asked,
        "values": dict(each.values),
    }
    told = each.progress
    if not isinstance(told, SearchProgress):
        return answer | {
            "fraction": told["progress_percent"] / 100.0,
            "doing": told["doing"],
            "seconds_left": told.get("estimated_remaining_s"),
            "best": told.get("best_so_far"),
        }
    best = None
    if told.best is not None:
        bare = replace(told.best, drawing=None, lengths=(), curve=None)  # type: ignore[arg-type]
        plain = progress_to_plain(replace(told, best=bare))
        best = {"measure": plain["measure"], **_plain_design(plain["best"], told.best, False)}
    return answer | {
        "fraction": told.fraction,
        "doing": told.doing,
        "seconds_left": told.seconds_left,
        "best": best,
    }


def _valid_json(value: Any) -> Any:
    """Plain data that is valid JSON: null for what is not a number, lists for tuples, and no more
    digits than mean anything."""
    if isinstance(value, Mapping):
        return {str(name): _valid_json(item) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_valid_json(item) for item in value]
    if isinstance(value, float):
        return float(f"{value:.{SIGNIFICANT_DIGITS}g}") if math.isfinite(value) else None
    return value
