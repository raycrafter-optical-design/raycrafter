"""Searches that hand back results made earlier, to show and test the search window (#593) with no
search behind it.

``search_examples.json.gz`` holds four reports as ``core.search_report.report_to_plain`` writes
them. The tube lenses and the light onto a detector are results of the real searches (December
2026), the better lens is a small real swap, and "nothing" is made up. How far to make things
adjustable is partly made up too: the searches do not work it out yet.
"""

from __future__ import annotations

import gzip
import json
from functools import lru_cache
from pathlib import Path

from raycrafter.core import search_forms as forms
from raycrafter.core.collection_adapter import sketch_of
from raycrafter.core.search_form import SearchForm
from raycrafter.core.search_report import (
    PRESENT,
    SearchProgress,
    SearchReport,
    report_from_plain,
)
from raycrafter.gui.search_pages import first_page_drawings
from raycrafter.gui.search_window import SearchWindow

EXAMPLES = Path(__file__).with_name("search_examples.json.gz")
NOTHING = "nothing"
STAGES = (
    "Read the lenses",
    "Try single lenses",
    "Try pairs",
    "Try groups of three",
    "Check the best in full",
    "Tolerancing the best designs",
)
GUIDE_CEILING = 0.945  # the real one for a 5 mm guide of NA 0.59 and the PDA45


@lru_cache(maxsize=1)
def _plain() -> dict:
    return json.loads(gzip.decompress(EXAMPLES.read_bytes()))


def example_report(name: str) -> SearchReport:
    """One of the reports: a form's key, or ``NOTHING``."""
    return report_from_plain(_plain()[name])


class ExampleRun:
    """A search that is as far as it is told to be."""

    def __init__(self, search: ExampleSearch) -> None:
        self.search = search
        self.fraction = 0.0
        self.ended = ""  # how: "finished early" or "cancelled"
        self.problem = ""  # why it fails, to try that

    def progress(self) -> SearchProgress:
        """How far it was told to be, with the second design as the best so far."""
        report = self.search.report
        has_best = self.fraction > 0.3 and len(report.designs) > 1
        return SearchProgress(
            fraction=self.fraction,
            stages=STAGES,
            stage=min(int(self.fraction * 1.25 * len(STAGES)), len(STAGES) - 1),
            doing="Design 5 of 12" if has_best else "",
            seconds_left=1100.0 * (1.0 - self.fraction),
            best=report.designs[1] if has_best else None,
            measure=report.measure,
            can_finish=has_best,
        )

    def finish_now(self) -> None:
        """Be at the end."""
        self.fraction, self.ended = 1.0, "finished early"

    def cancel(self) -> None:
        """Be stopped."""
        self.ended = "cancelled"

    def report(self) -> SearchReport | None:
        """The example, once it is at the end."""
        if self.problem:
            raise RuntimeError(self.problem)
        return self.search.report if self.fraction >= 1.0 else None


class ExampleSearch:
    """One search: its form and its report."""

    def __init__(self, form: SearchForm, report: SearchReport) -> None:
        self.form = form
        self.report = report
        self.values: dict = {}  # those it was last started with
        self.run: ExampleRun | None = None

    def start(self, values) -> ExampleRun:
        """Start, with nothing done yet."""
        self.values = dict(values)
        self.run = ExampleRun(self)
        return self.run

    def design(self, key: str) -> str:
        """In place of the design, its key."""
        return key


def example_searches() -> list[ExampleSearch]:
    """Every search the window can offer; the tube lens's report where there is no example."""
    tube = example_report(forms.TUBE_LENS)
    better = example_report(forms.BETTER_LENS)
    present = next(design for design in better.beside if design.kind == PRESENT)
    lenses = tuple((number, part.part_number) for number, part in enumerate(present.parts))
    return [
        ExampleSearch(forms.tube_lens_form(), tube),
        ExampleSearch(forms.scan_lens_form(), tube),
        ExampleSearch(forms.scan_and_tube_form(), tube),
        ExampleSearch(forms.expander_form(), tube),
        ExampleSearch(
            forms.onto_detector_form(lambda _values: GUIDE_CEILING, sketch_of),
            example_report(forms.ONTO_DETECTOR),
        ),
        ExampleSearch(
            forms.better_lens_form(lenses, 0, "expand the beam 3 times", present.drawing), better
        ),
    ]


def example_window() -> tuple[SearchWindow, dict[str, ExampleSearch]]:
    """The window with the example searches, and those by their forms' keys."""
    searches = example_searches()
    window = SearchWindow(searches, first_page_drawings())
    return window, {search.form.key: search for search in searches}
