"""The past searches joined to the searches of the window (#593): saved as they end, found again, and
brought back with their designs."""

from __future__ import annotations

import copy
import functools
import json
from dataclasses import replace

import pytest

from raycrafter.control import past_searches
from raycrafter.control.lens_search_jobs import (
    BetterLensSearch,
    JudgedDesign,
    LensSearchJobs,
    joined_searches,
)
from raycrafter.control.past_searches import LENS_GONE, PastSearches
from raycrafter.core import lens_swap_adapter
from raycrafter.core import search_forms as forms
from raycrafter.core.build_fingerprint import MadeWith, made_with_now
from raycrafter.core.design_fingerprint import design_fingerprint
from raycrafter.core.lens_swap import find_better_lenses
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.saved_searches import CANNOT_BE_READ, STOPPED_EARLY
from raycrafter.core.search_report import OWN, SearchReport, report_to_plain
from raycrafter.core.state import new_element_id, state_to_dict
from tests.test_unit.test_lens_swap import expander, small_table


class Jobs(LensSearchJobs):
    """In place of the worker processes: every search ends at once with what it is given."""

    def __init__(self, result: dict) -> None:
        self.given = json.loads(json.dumps(result))  # as it comes from another process
        self.started: list[tuple] = []

    def start(self, *what) -> str:
        self.started.append(what)
        return "job"

    def status(self, _job) -> dict:
        return {"state": "done"}

    def result(self, _job) -> dict:
        return self.given


@pytest.fixture(scope="module")
def found():
    """What the worker replies for a better lens in an expander."""
    bench = expander()
    with pytest.MonkeyPatch.context() as patch:
        few = functools.partial(find_better_lenses, table=small_table())
        patch.setattr(lens_swap_adapter, "find_better_lenses", few)
        values = lens_swap_adapter.joined_form(bench, 1).starting_values()
        result = lens_swap_adapter.run(values, lambda _news: None, lambda: False, bench)
    now = made_with_now()
    return {
        "report": report_to_plain(result.report),
        "benches": {key: state_to_dict(state) for key, state in result.benches.items()},
        "versions": {},
        "made_with": {"version": now.version, "code": now.code, "catalogue": now.catalogue},
    }


class Program:
    """RayCrafter with a bench, as the past searches see it."""

    def __init__(self, found: dict, bench=None) -> None:
        self.bench = bench or expander()
        self.jobs = Jobs(found)
        self.searches = joined_searches(self.jobs, lambda: self.bench)
        self.past = PastSearches(self.searches, lambda: self.bench, self.jobs)

    def run(self, search, values) -> SearchReport:
        """Search to the end, as the window does it."""
        asked = self.past.asked(search, values)
        run = search.start(values)
        report = run.report()
        self.past.keep(asked, run, report)
        return report


@pytest.fixture
def program(found):
    return Program(found)


def better(program, index=1) -> BetterLensSearch:
    return BetterLensSearch(lambda: program.bench, index, program.jobs)


def tube_values(program) -> tuple:
    tube = program.searches[0]
    return tube, tube.form.starting_values()


def test_a_search_is_found_again_only_with_the_same_values(program):
    tube, values = tube_values(program)
    assert program.past.match(tube, values) is None
    program.run(tube, values)
    saved = program.past.match(tube, values)
    assert saved is not None and saved.name == "Tube lens" and saved.designs > 1
    assert program.past.match(tube, {**values, "angle_deg": 9.0}) is not None  # it is not shown
    assert program.past.match(tube, {**values, "focal_mm": 180.0}) is None
    assert program.past.match(tube, {**values, "any_coating": True}) is None
    program.bench.elements[0].z += 5.0  # which this search does not begin with
    assert program.past.match(tube, values) is not None


def test_another_program_or_catalogue_has_no_match(program, monkeypatch):
    tube, values = tube_values(program)
    program.run(tube, values)
    now = made_with_now()
    for other in (
        MadeWith("0.0.1", now.code, now.catalogue),
        MadeWith(now.version, "other", now.catalogue),
        MadeWith(now.version, now.code, "other"),
    ):
        monkeypatch.setattr(past_searches, "made_with_now", lambda other=other: other)
        assert program.past.match(tube, values) is None
        assert len(program.past.marks(program.past.listed[0])) == 1
        assert program.past.recall(program.past.listed[0]).report.designs  # it still opens


def test_what_the_worker_ran_counts_not_what_the_window_runs(found):
    """In a checkout the code may be changed while the window is open: the next worker has the new."""
    changed = copy.deepcopy(found)
    changed["made_with"]["code"] = "newer"
    program = Program(changed)
    tube, values = tube_values(program)
    program.run(tube, values)
    assert program.past.listed[0].made_with.code == "newer"
    assert program.past.match(tube, values) is None


def test_one_stopped_early_is_listed_but_is_no_match(found):
    stopped = copy.deepcopy(found)
    stopped["report"]["stopped"] = True
    program = Program(stopped)
    tube, values = tube_values(program)
    program.run(tube, values)
    (saved,) = program.past.listed
    assert program.past.marks(saved) == [STOPPED_EARLY]
    assert program.past.match(tube, values) is None
    stopped["report"]["designs"] = []
    program.jobs.given = stopped
    program.run(tube, {**values, "focal_mm": 180.0})
    assert program.past.listed == [saved]  # with nothing to show it is not kept


def test_a_search_that_begins_with_the_bench_is_found_only_for_that_bench(program):
    search = better(program)
    values = search.form.starting_values()
    program.run(search, values)
    assert program.past.match(better(program), values) is not None
    for element in program.bench.elements:
        element.element_id = new_element_id()  # as when its file is opened again
    assert program.past.match(better(program), values) is not None
    program.bench.elements[0].locked_to_next ^= True  # no other light, but other gaps to set
    assert program.past.match(better(program), values) is None


def search_of(program, key):
    return next(search for search in program.searches if search.form.key == key)


def test_the_bench_counts_for_the_phantom_s_light_and_not_for_a_guide_s(program):
    phantom, guide = (search_of(program, key) for key in (forms.PHANTOM_PATH, forms.ONTO_DETECTOR))
    values = {search: search.form.starting_values() for search in (phantom, guide)}
    assert guide.starting_bench(values[guide]) is None
    assert phantom.starting_bench(values[phantom]) is program.bench
    for search in (phantom, guide):
        program.run(search, values[search])
        assert program.past.match(search, values[search]) is not None
    program.bench.fields[0].wavelength_nm += 5.0
    assert program.past.match(phantom, values[phantom]) is None
    assert program.past.match(guide, values[guide]) is not None


def test_a_search_from_when_one_form_had_both_sources_opens_at_that_of_its_source(program):
    """Until #616 a drop-down in one form said whether the light was a guide's or the phantom's."""
    phantom, guide = (search_of(program, key) for key in (forms.PHANTOM_PATH, forms.ONTO_DETECTOR))
    both = {**guide.form.starting_values(), **phantom.form.starting_values(), "field_mm": 0.6}
    for source, now_in in (("phantom", phantom), ("guide", guide)):
        asked = program.past.asked(guide, {**both, "source": source})
        run = guide.start(both)
        program.past.keep(asked, run, run.report())
        saved = program.past.listed[0]
        assert saved.search == now_in.form.key and program.past.recall(saved).report.designs
        search, values = program.past.to_change(saved)
        assert search is now_in and values["field_mm"] == 0.6


def test_a_result_comes_back_as_it_was_in_another_window(found):
    first = Program(found)
    tube, values = tube_values(first)
    report = first.run(tube, values)
    second = Program(found)
    recalled = second.past.recall(second.past.listed[0])
    assert report_to_plain(recalled.report) == report_to_plain(report)
    for design in report.everything:
        then = found["benches"][design.key]
        assert json.loads(json.dumps(state_to_dict(recalled.search.design(design.key)))) == (
            json.loads(json.dumps(then))
        )
    # Its designs are its own: those of the window's search stay what they are
    assert recalled.search is not second.searches[0] and not second.searches[0].benches


def test_a_better_lens_opens_on_its_bench_or_with_the_bench_as_it_was(program):
    search = better(program)
    program.run(search, search.form.starting_values())
    key = "found 1"
    recalled = program.past.recall(program.past.listed[0])
    assert not program.past.is_bench_changed(recalled.search)
    program.bench.elements[0].label = "mine"  # no light: it stays
    opened = recalled.search.design(key)
    assert opened.elements[0].label == "mine"

    program.bench = expander()
    program.bench.elements[0].z -= 20.0
    assert program.past.is_bench_changed(recalled.search)
    again = recalled.search.design(key)
    assert design_fingerprint(again) == design_fingerprint(opened)


def test_the_values_of_a_better_lens_need_the_lens(program):
    search = better(program)
    values = {**search.form.starting_values(), "same_kind": True}
    program.run(search, values)
    (saved,) = program.past.listed
    same, filled = program.past.to_change(saved)
    assert same.form.key == forms.BETTER_LENS and filled == values

    lens = program.bench.elements[1]
    program.bench.elements.insert(
        0, make_paraxial_lens(100.0, lens.z - 60.0)
    )  # it is the third now
    _search, filled = program.past.to_change(saved)
    assert filled["lens"] == 2 and "times" not in filled  # which follows the design there is now

    program.bench.elements.remove(lens)
    assert program.past.why_not_change(saved) == LENS_GONE
    with pytest.raises(ValueError, match="not on the bench"):
        program.past.to_change(saved)
    assert program.past.recall(saved).report.designs  # the result still opens


def test_a_result_that_makes_no_sense_here_is_said_to_be_unreadable(program, monkeypatch):
    tube, values = tube_values(program)
    program.run(tube, values)
    result = past_searches.read_result(program.past.listed[0])
    for spoil in (
        lambda plain: plain["report"].update(designs="many"),
        lambda plain: next(iter(plain["designs"]["benches"].values())).update(new_thing=1),
        lambda plain: plain.pop("designs"),
        lambda plain: plain["report"].pop("measure"),
    ):
        spoiled = copy.deepcopy(result)
        spoil(spoiled)
        monkeypatch.setattr(past_searches, "read_result", lambda _saved, it=spoiled: it)
        with pytest.raises(ValueError, match=CANNOT_BE_READ):
            program.past.recall(program.past.listed[0])


def test_a_figure_that_a_later_version_added_is_passed_over(program, monkeypatch):
    tube, values = tube_values(program)
    program.run(tube, values)
    result = past_searches.read_result(program.past.listed[0])
    result["report"]["new_figure"] = 1
    monkeypatch.setattr(past_searches, "read_result", lambda _saved: result)
    assert program.past.recall(program.past.listed[0]).report.designs


def test_removing_and_clearing(program):
    tube, values = tube_values(program)
    for focal_mm in (100.0, 150.0, 200.0):
        program.run(tube, {**values, "focal_mm": focal_mm})
    assert program.past.remove(program.past.listed[1])
    assert [saved.values["focal_mm"] for saved in program.past.listed] == [200.0, 100.0]
    assert program.past.clear() and program.past.listed == []


def test_a_design_added_to_a_better_lens_search_is_kept_and_leaves_the_others_openable(found):
    program = Program(found)
    bench = program.bench
    search = BetterLensSearch(lambda: program.bench, 1, program.jobs)
    values = search.form.starting_values()
    asked = program.past.asked(search, values)
    run = search.start(values)
    report = run.report()
    saved = program.past.keep(asked, run, report)
    mine = copy.deepcopy(bench)
    mine.elements[1].z += 3.0
    design = replace(report.designs[0], key="Mine", title="Mine", kind=OWN)
    run.search.add_own("Mine", JudgedDesign(design, state_to_dict(mine), []), asked.bench)
    program.past.keep_again(saved, asked, run.search, replace(report, own=(design,)))

    (listed,) = program.past.listed
    assert listed.designs == len(report.designs)
    assert program.past.match(search, values) is not None  # it was not part of what was asked
    recalled = program.past.recall(listed)
    assert [each.key for each in recalled.report.own] == ["Mine"]
    opened = recalled.search.design("Mine")
    assert design_fingerprint(opened) == design_fingerprint(mine)
    program.bench = opened  # the user's design on the bench: it is no design of the search
    first = report.designs[0].key
    for each in (run.search, recalled.search):
        assert each.is_bench_changed
        assert each.design(first).elements[0].z == bench.elements[0].z

    program.past.remove(saved)
    program.past.keep_again(saved, asked, run.search, report)
    assert not saved.file.exists()  # what the user removed does not come back
