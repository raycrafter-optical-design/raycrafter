"""Searches that hand back results made earlier, to show and test the search window (#593) with no
search behind it.

``search_examples.json.gz`` holds four reports as ``core.search_report.report_to_plain`` writes
them. The tube lenses and the light onto a detector are results of the real searches (December
2026), the better lens is a small real swap, and "nothing" is made up. How far to make things
adjustable is partly made up too: the searches do not work it out yet.
"""

from __future__ import annotations

import copy
import gzip
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from raycrafter.api import Bench
from raycrafter.control.past_searches import PastSearches
from raycrafter.core import search_forms as forms
from raycrafter.core.better_lens_form import better_lens_form
from raycrafter.core.collection_adapter import joined_phantom_form, sketch_of
from raycrafter.core.scan_relay_form import scan_and_tube_form
from raycrafter.core.search_curve import ANGLES, finer
from raycrafter.core.search_form import SearchForm
from raycrafter.core.search_report import (
    PRESENT,
    Curve,
    CurvePoint,
    ReportedDesign,
    SearchProgress,
    SearchReport,
    report_from_plain,
)
from raycrafter.core.source_forms import collimator_form, imaging_form
from raycrafter.core.state import OpticalState
from raycrafter.gui.search_pages import first_page_drawings
from raycrafter.gui.search_window import SearchWindow

EXAMPLES = Path(__file__).with_name("search_examples.json.gz")
NOTHING = "nothing"
STAGES = (
    "Reading the lenses",
    "Trying single lenses",
    "Trying pairs",
    "Trying groups of three",
    "Checking the best in full",
    "Tolerancing the best designs",
)


@lru_cache(maxsize=1)
def phantom_bench() -> OpticalState:
    """A tissue phantom behind a water immersion objective."""
    made = Bench(empty=True)
    made.set_finite_object(True)
    made.set_field_wavelengths([520.0])
    made.set_source_medium("WATER")
    made.add_objective(12.5, 0.8, 1.333, working_distance_mm=3.0)
    made.set_tissue_phantom("ZINTER_2011_LS100")
    return made._state()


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
        self.made_with = None  # this very program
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


class ExampleCurve:
    """A finer curve that is ready when first asked for: straight lines between what is known."""

    def __init__(self, design: ReportedDesign, problem: str) -> None:
        self.design, self.problem = design, problem

    def curve(self) -> Curve | None:
        """The curve."""
        known = self.design.curve
        if self.problem or known is None:
            raise RuntimeError(self.problem)
        angles = np.linspace(known.points[0].at, known.points[-1].at, ANGLES)
        strehls = np.interp(
            angles, [each.at for each in known.points], [each.design for each in known.points]
        )
        return finer(
            known,
            [
                CurvePoint(float(at), float(strehl), place_mm=200.0 * math.tan(math.radians(at)))
                for at, strehl in zip(angles, strehls, strict=True)
            ],
        )


class ExampleSearch:
    """One search: its form and its report."""

    def __init__(self, form: SearchForm, report: SearchReport) -> None:
        self.form = form
        self.report = report
        self.values: dict = {}  # those it was last started with
        self.run: ExampleRun | None = None
        self.curves_asked: list[str] = []
        self.curve_problem = ""  # why no curve can be worked out, to try that

    def form_to_start(self) -> SearchForm:
        """Its form."""
        return self.form

    def start(self, values) -> ExampleRun:
        """Start, with nothing done yet."""
        self.values = dict(values)
        self.run = ExampleRun(self)
        return self.run

    def curve(self, design: ReportedDesign) -> ExampleCurve:
        """Start on the design's finer curve: a made-up one."""
        self.curves_asked.append(design.key)
        return ExampleCurve(design, self.curve_problem)

    def design(self, key: str) -> str:
        """In place of the design, its key."""
        return key

    def judged(self, key: str) -> str:
        """As ``design``."""
        return self.design(key)

    def versions(self, _key: str) -> list:
        """None: there is only the one."""
        return []

    def starting_bench(self, _values) -> None:
        """None: it does not begin with the bench."""
        return None

    def designs_as_plain(self) -> dict:
        """No more than whose they are."""
        return {"of": self.form.key}

    def with_designs(self, plain, _values, _bench) -> ExampleSearch:
        """A search of its own, as the real ones give."""
        if plain != {"of": self.form.key}:
            raise ValueError("these are not its designs")
        return copy.copy(self)


def example_searches() -> list[ExampleSearch]:
    """Every search the window can offer; the tube lens's report where there is no example."""
    tube = example_report(forms.TUBE_LENS)
    better = example_report(forms.BETTER_LENS)
    present = next(design for design in better.beside if design.kind == PRESENT)
    lenses = tuple((number, part.part_number) for number, part in enumerate(present.parts))
    return [
        ExampleSearch(forms.tube_lens_form(), tube),
        ExampleSearch(forms.scan_lens_form(), tube),
        ExampleSearch(forms.expander_form(), tube),
        ExampleSearch(scan_and_tube_form(), tube),
        ExampleSearch(scan_and_tube_form(to_mirror=True), tube),
        ExampleSearch(joined_phantom_form(phantom_bench), example_report(forms.ONTO_DETECTOR)),
        ExampleSearch(
            forms.onto_detector_form(sketch_of),
            example_report(forms.ONTO_DETECTOR),
        ),
        ExampleSearch(collimator_form(), tube),
        ExampleSearch(imaging_form(), tube),
        ExampleSearch(
            better_lens_form(
                lenses,
                0,
                {"expand": "change the width of the beam"},
                "expand",
                {"expand": 3.0},
                207.0,
                "486, 555, 656 nm",
                present.drawing,
                "",
            ),
            better,
        ),
    ]


def example_window(with_past: bool = False) -> tuple[SearchWindow, dict[str, ExampleSearch]]:
    """The window with the example searches, and those by their forms' keys; ``with_past`` also with
    the past searches, which are saved in the folder of the test."""
    searches = example_searches()
    past = PastSearches(searches, OpticalState, None) if with_past else None
    window = SearchWindow(searches, first_page_drawings(), past=past)
    return window, {search.form.key: search for search in searches}
