"""The past searches of the search window (#593): saves each search that ends, finds the one that was
asked the same, and brings it back with its designs.

``PastSearches`` joins the files (``core.saved_searches``) to the window's searches
(``lens_search_jobs``). When a saved search may stand in for a new one is ``SavedSearch.answers``.
No Qt.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from raycrafter.control.lens_search_jobs import BetterLensSearch, LensSearchJobs
from raycrafter.core.better_lens_form import LENS, LONGEST, TIMES
from raycrafter.core.build_fingerprint import MadeWith, made_with_now
from raycrafter.core.lens_swap_request import swap_problem
from raycrafter.core.past_search_words import best_of, said_values
from raycrafter.core.saved_searches import (
    CANNOT_BE_READ,
    FROM_ANOTHER_VERSION,
    NEWER_VERSION,
    Discard,
    SaidValue,
    SavedSearch,
    clear_searches,
    export_search,
    import_search,
    question_of,
    read_result,
    remove_search,
    rewrite_search,
    save_search,
    saved_searches,
)
from raycrafter.core.search_forms import (
    BETTER_LENS,
    ONTO_DETECTOR,
    PHANTOM_INTO_GUIDE,
    PHANTOM_PATH,
)
from raycrafter.core.search_report import (
    RunningSearch,
    Search,
    SearchReport,
    drawn_straight,
    report_from_plain,
    report_to_plain,
)
from raycrafter.core.state import OpticalState, PlacedLens, state_from_dict, state_to_dict

FOR_LIGHT = (ONTO_DETECTOR, PHANTOM_PATH, PHANTOM_INTO_GUIDE)
LENS_GONE = "Its lens is not on the bench"


@dataclass(frozen=True)
class AskedSearch:
    """What a search was started with, noted as it starts: the form and the bench may be changed
    while it runs."""

    values: dict[str, Any]
    line: str
    said: tuple[SaidValue, ...]
    question: str
    bench: dict | None
    lens: str


@dataclass(frozen=True)
class RecalledSearch:
    """A saved search brought back: what it was started with, its report, and the ``Search`` that has
    its designs."""

    saved: SavedSearch
    asked: AskedSearch
    report: SearchReport
    search: Search


class PastSearches:
    """See the module docstring.

    Parameters
    ----------
    searches : sequence of Search
        Those of the window's first page. A search for a better lens is made when it is needed.
    now : callable
        Gives the bench as it is by then.
    jobs : LensSearchJobs

    Attributes
    ----------
    listed : list of SavedSearch
        The newest first, as they were when they were last looked at (``refresh``).
    """

    def __init__(
        self, searches: Sequence[Search], now: Callable[[], OpticalState], jobs: LensSearchJobs
    ) -> None:
        self.searches = {search.form.key: search for search in searches}
        self.now, self.jobs = now, jobs
        self.listed: list[SavedSearch] = []
        self.refresh()

    def refresh(self) -> None:
        """Look at the files again: another window may have saved one, or removed it."""
        self.listed = saved_searches()

    def marks(self, saved: SavedSearch) -> list[str]:
        """Why it does not stand in for a new search (``SavedSearch.marks``)."""
        return saved.marks(made_with_now())

    # ------------------------------------------------------------------ saving

    def asked(self, search: Search, values: Mapping[str, Any]) -> AskedSearch:
        """What a search is asked that is started now with these values."""
        bench = search.starting_bench(values)
        lens = ""
        if bench is not None and search.form.key == BETTER_LENS:
            lens = _part_at(bench, values[LENS])
        return AskedSearch(
            dict(values),
            search.form.asked(values),
            said_values(search.form, values, bench is not None),
            question_of(search.form, values, bench),
            None if bench is None else state_to_dict(bench),
            lens,
        )

    def keep(
        self, asked: AskedSearch, run: RunningSearch, report: SearchReport
    ) -> SavedSearch | None:
        """Save a search that has ended, and return what was saved. One that was ended before it
        found anything is not kept: None, as where it could not be written."""
        if report.stopped and not report.designs:
            return None
        saved = _saved_of(asked, run.search, report, run.made_with)
        kept = save_search(saved, _result_of(asked, run.search, report))
        self.refresh()
        return kept

    def export(
        self,
        saved: SavedSearch | None,
        asked: AskedSearch,
        search: Search,
        report: SearchReport,
        target: Path,
    ) -> None:
        """Write a result as it is now to a file of the user's; ``saved`` is what it was kept as, None
        if it could not be kept.

        Raises
        ------
        OSError
            If it cannot be written.
        """
        head = saved or _saved_of(asked, search, report, None)
        export_search(head, _result_of(asked, search, report), target)

    def bring_in(self, source: Path) -> SavedSearch:
        """Read such a file, and list it with the past searches.

        Raises
        ------
        ValueError
            If it cannot be read, in words for the user.
        """

        def check(saved: SavedSearch) -> None:
            try:
                self.recall(saved)
            except ValueError as problem:
                if NEWER_VERSION in saved.marks(made_with_now()):
                    raise ValueError(FROM_ANOTHER_VERSION) from problem
                raise

        saved = import_search(source, check)
        self.refresh()
        return saved

    def keep_again(
        self, saved: SavedSearch, asked: AskedSearch, search: Search, report: SearchReport
    ) -> None:
        """Write a saved search again with the designs that the user added to it. Nothing else of it
        changes, nor its place in the list."""
        rewrite_search(saved, _result_of(asked, search, report))

    # ------------------------------------------------------------------ finding

    def match(self, search: Search, values: Mapping[str, Any]) -> SavedSearch | None:
        """The saved search that gives what this one would, if it were started now; None if there
        is none."""
        made_with = made_with_now()
        # The bench is asked for, and its fingerprint taken, only if there is anything to compare
        alike = [
            saved
            for saved in self.listed
            if saved.search == search.form.key and saved.answers(saved.question, made_with)
        ]
        if not alike:
            return None
        question = question_of(search.form, values, search.starting_bench(values))
        return next((saved for saved in alike if saved.answers(question, made_with)), None)

    def recall(self, saved: SavedSearch) -> RecalledSearch:
        """Bring a saved search back, with its designs.

        Raises
        ------
        ValueError
            If it cannot be read, in words for the user.
        """
        result = read_result(saved)
        try:
            bench = None if result["bench"] is None else state_from_dict(result["bench"])
            search = self._search_of(saved, bench)
            found = search.with_designs(result["designs"], saved.values, bench)
            asked = AskedSearch(
                saved.values, saved.asked, saved.said, saved.question, result["bench"], saved.lens
            )
            report = report_from_plain(result["report"])
            if saved.search in FOR_LIGHT:
                report = drawn_straight(report, found.design)
            return RecalledSearch(saved, asked, report, found)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as problem:
            # Another version may have written what this one does not know
            raise ValueError(CANNOT_BE_READ) from problem

    def _search_of(self, saved: SavedSearch, bench: OpticalState | None) -> Search:
        """The search of that kind; for a better lens, with the form for the bench it had then."""
        if saved.search in self.searches:
            return self.searches[saved.search]
        if saved.search != BETTER_LENS or bench is None:
            raise ValueError(f"there is no search {saved.search!r}")
        search = BetterLensSearch(lambda: bench, saved.values[LENS], self.jobs)
        search.now = self.now
        return search

    def is_bench_changed(self, search: Search) -> bool:
        """True for a search for a better lens whose design is no longer on the bench."""
        return isinstance(search, BetterLensSearch) and search.is_bench_changed

    # ------------------------------------------------------------------ its values again

    def why_not_change(self, saved: SavedSearch) -> str:
        """Why its values cannot be changed for a new search now; empty if they can."""
        if saved.search in self.searches or self._lens_index(saved) is not None:
            return ""
        return LENS_GONE

    def to_change(self, saved: SavedSearch) -> tuple[Search, dict[str, Any]]:
        """The search to start anew, and the values to fill its form with. That for a better lens is
        made for the design on the bench now, whose own values then count where the form follows it.

        Raises
        ------
        ValueError
            If it cannot be, with the reason (``why_not_change``).
        """
        if saved.search in self.searches:
            return self.searches[saved.search], saved.values
        index = self._lens_index(saved)
        if index is None:
            raise ValueError(LENS_GONE)
        search = BetterLensSearch(self.now, index, self.jobs)
        values = {**saved.values, LENS: index}
        if question_of(search.form, values, self.now()) != saved.question:
            del values[TIMES]  # it was that of another design
            if not values[LONGEST]:  # a length that does not count, likewise
                del values["longest"]
        return search, values

    def _lens_index(self, saved: SavedSearch) -> int | None:
        """Where the lens that was to be replaced is on the bench now; None if it is not there, or
        cannot be swapped any more."""
        bench, then = self.now(), saved.values.get(LENS)
        places = [
            place
            for place in range(len(bench.elements))
            if saved.lens
            and _part_at(bench, place) == saved.lens
            and swap_problem(bench, place) is None
        ]
        return then if then in places else next(iter(places), None)

    # ------------------------------------------------------------------ removing

    def remove(self, saved: SavedSearch, discard: Discard | None = None) -> bool:
        """Remove one; False if that is not possible. ``discard``: how, as ``remove_search``."""
        removed = remove_search(saved, discard)
        self.refresh()
        return removed

    def clear(self, discard: Discard | None = None) -> bool:
        """Remove them all; False if that is not possible. ``discard``: how, as ``remove_search``."""
        cleared = clear_searches(discard)
        self.refresh()
        return cleared


def _saved_of(
    asked: AskedSearch, search: Search, report: SearchReport, made_with: MadeWith | None
) -> SavedSearch:
    measure, best = best_of(report)
    return SavedSearch(
        search=search.form.key,
        name=search.form.name,
        question=asked.question,
        values=asked.values,
        asked=asked.line,
        said=asked.said,
        made_with=made_with or made_with_now(),
        is_stopped=report.stopped,
        designs=len(report.designs),
        measure=measure,
        best=best,
        lens=asked.lens,
    )


def _result_of(asked: AskedSearch, search: Search, report: SearchReport) -> dict[str, Any]:
    return {
        "report": report_to_plain(report),
        "designs": search.designs_as_plain(),
        "bench": asked.bench,
    }


def _part_at(bench: OpticalState, index: int) -> str:
    """What the lens at that place is called: its part number, or its name."""
    if not 0 <= index < len(bench.elements):
        return ""
    element = bench.elements[index]
    return (element.part_number or element.name) if isinstance(element, PlacedLens) else ""
