"""The search for a better lens in the search window (#593): its form for a bench, its report, and the
design that is opened."""

from __future__ import annotations

import copy
import dataclasses
import functools
import json

import pytest

from raycrafter.control import lens_search_jobs
from raycrafter.core import lens_swap_adapter as adapter
from raycrafter.core.design_fingerprint import design_fingerprint
from raycrafter.core.design_form import design_now
from raycrafter.core.design_request import EXPAND, RELAY
from raycrafter.core.lens_swap import find_better_lenses
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.search_report import FOUND, PRESENT, report_from_plain, report_to_plain
from raycrafter.core.state import state_to_dict
from raycrafter.gui.search_list import two_lines
from tests.test_unit.test_lens_swap import expander, relay, small_table


@pytest.fixture(scope="module")
def searched():
    """A 3x expander, what was told while its second lens was searched for, and the result."""
    told, bench = [], expander()
    with pytest.MonkeyPatch.context() as patch:
        few = functools.partial(find_better_lenses, table=small_table())
        patch.setattr(adapter, "find_better_lenses", few)
        values = adapter.joined_form(bench, 1).starting_values()
        result = adapter.run(values, told.append, lambda: False, bench)
    return bench, told, result


def test_the_form_is_made_for_the_bench():
    form = adapter.joined_form(expander(), 1)
    values = form.starting_values()
    assert values["lens"] == 1 and values["task"] == EXPAND
    assert form.problem(values) == ("", "") and form.sketch(values).chosen == 1
    assert "AC508-150-A" in form.asked(values)
    rows = {row.key: row for row in form.every_row}
    # It is not adjusted, so what it magnifies means nothing yet, and the form says so
    assert not rows["times"].shown(values) and "not adjusted" in form.hints(values)["task"]
    assert any("486, 555, 656 nm" in heading for heading, _words in form.outlook(values))
    assert dict(rows["task"].boxes[0].choices).keys() == {EXPAND, "focus", "collimate"}
    assert adapter.joined_form(relay(), 0).starting_values()["task"] == RELAY


def test_a_slow_part_is_named_before_the_search():
    bench = expander()
    bench.elements.append(make_paraxial_lens(100.0, 350.0))
    form = adapter.joined_form(bench, 1)
    words = " ".join(" ".join(each) for each in form.outlook(form.starting_values()))
    assert "an ideal lens" in words and "much longer" in words


def test_a_magnification_that_was_typed_is_asked_for(searched):
    bench = copy.deepcopy(searched[2].benches["found 1"])  # an adjusted one
    form = adapter.joined_form(bench, 1)
    values = form.starting_values()
    assert values["times"] == pytest.approx(3.0, abs=0.01)
    assert adapter.request_of(values, bench).magnification is None  # exactly as it is
    typed = adapter.request_of({**values, "times": 2.9, "times_within": 2.0}, bench)
    assert (typed.magnification, typed.magnification_tolerance_percent) == (2.9, 2.0)
    assert typed.longest_mm is None
    assert adapter.request_of({**values, "limit_length": True}, bench).longest_mm > 200.0


def test_the_report_has_the_other_lenses_and_ones_own_beside_them(searched):
    _bench, told, result = searched
    report = result.report
    assert report.designs[0].swapped.part_number == "ACA254-150-A"
    assert {each.kind for each in report.designs} == {FOUND}
    assert [each.kind for each in report.beside] == [PRESENT] * 2
    assert set(result.benches) == {each.key for each in report.everything}
    for design in report.everything:  # the list has the bench's own figure
        assert design.value == pytest.approx(design_now(result.benches[design.key], EXPAND).quality)
    values = [each.value for each in report.designs]
    assert values == sorted(values) and not report.measure.higher_is_better
    assert report.designs[0].parts[-1].gap_after_mm is None  # parallel light: any distance will do
    plain = json.loads(json.dumps(report_to_plain(report)))
    assert json.loads(json.dumps(report_to_plain(report_from_plain(plain)))) == plain
    assert [each.fraction for each in told] == sorted(each.fraction for each in told)
    assert told[-1].best.swapped.part_number == "ACA254-150-A" and told[-1].can_finish


def test_the_list_says_of_a_lens_that_it_loses_clearly_more_light(searched):
    bench, _told, _result = searched
    request = adapter.request_of(adapter.joined_form(bench, 1).starting_values(), bench)
    found = find_better_lenses(bench, request, table=small_table())
    present = dataclasses.replace(found.present, transmission=0.97)
    others = [each for each in found.designs if not each.is_present_lens]
    dark = dataclasses.replace(others[0], transmission=0.67, coating_unknown=False)
    nearly = dataclasses.replace(others[1], transmission=0.93)
    result = dataclasses.replace(found, designs=[dark, nearly, present])
    first, second = adapter.report_of("", result, bench).report.designs
    assert first.warning == "light lost in the lens 33.0 %" and second.warning == ""
    assert {fact.name: fact.value for fact in first.facts}["Light lost in the lens"] == "33.0 %"
    assert first.warning in two_lines(first, 0.0, None)[1]


def test_a_design_is_opened_on_the_bench_as_it_is_by_then(searched):
    bench, _told, result = searched
    now = copy.deepcopy(bench)
    now.elements[1].label = "my lens"  # no change to the light
    known = {design_fingerprint(bench), design_fingerprint(result.benches["found 1"])}
    opened = adapter.swapped_bench(now, known, result.benches["found 1"], 1)
    assert opened.elements[1].part_number == "ACA254-150-A"
    assert opened.elements[1].label == "my lens"
    assert design_fingerprint(opened) == design_fingerprint(result.benches["found 1"])
    # Then the second, in place of the first
    second = adapter.swapped_bench(opened, known, result.benches["found 2"], 1)
    assert design_fingerprint(second) == design_fingerprint(result.benches["found 2"])
    now.elements[0].z += 1.0
    with pytest.raises(ValueError, match="has changed"):
        adapter.swapped_bench(now, known, result.benches["found 1"], 1)


def test_the_window_s_search_begins_with_the_bench_and_not_with_another():
    asked, bench = [], expander()

    class Jobs:
        def start(self, *what):
            asked.append(what)
            return "job"

    search = lens_search_jobs.BetterLensSearch(lambda: bench, 1, Jobs())
    values = search.form.starting_values()
    search.start(values)
    assert asked == [("better lens", values, state_to_dict(bench))]
    bench.elements[0].z += 1.0
    with pytest.raises(ValueError, match="has changed"):
        search.start(values)
    with pytest.raises(ValueError, match="no element"):
        lens_search_jobs.BetterLensSearch(lambda: bench, 7, Jobs())


def test_a_space_and_a_pulse_limit_are_asked_for_and_say_if_they_are_in_the_way(monkeypatch):
    bench = expander()
    values = adapter.joined_form(bench, 1).starting_values()
    values |= {"free_space": True, "free_mm": 100.0, "free_where": "between"}
    values |= {"pulse": True, "pulse_fs": 100.0, "stretched_fs": 101.0}
    request = adapter.request_of(values, bench)
    assert (request.free_space_mm, request.free_space_at) == (100.0, "between")
    assert (request.pulse_fs, request.longest_pulse_fs) == (100.0, 101.0)
    few = functools.partial(find_better_lenses, table=small_table())
    monkeypatch.setattr(adapter, "find_better_lenses", few)
    report = adapter.run(values, lambda news: None, lambda: False, bench).report
    assert report.designs == () and "pulse" in report.why_nothing.lower()
    assert "pulse" in [row for row, _words in report.try_instead]
    values["stretched_fs"] = 400.0
    report = adapter.run(values, lambda news: None, lambda: False, bench).report
    facts = {fact.name: fact.value for fact in report.designs[0].facts}
    assert float(facts["Free space"].split()[0]) >= 99.9
    assert 100.0 < float(facts["Pulses behind"].split()[0]) <= 400.0


def test_a_search_that_was_cancelled_does_not_change_which_lens_is_swapped(searched):
    bench, _told, result = searched  # it was for lens 1

    class Jobs:
        def start(self, *_what):
            return "job"

        def cancel(self, _job):
            return {}

        def status(self, _job):
            return {"state": "done"}

        def result(self, _job):
            benches = {key: state_to_dict(each) for key, each in result.benches.items()}
            report = report_to_plain(result.report)
            return {"benches": benches, "report": report, "versions": {}}

    search = lens_search_jobs.BetterLensSearch(lambda: bench, 1, Jobs())
    values = search.form.starting_values()
    run = search.start(values)
    assert run.report() is not None
    search.start({**values, "lens": 0}).cancel()
    opened = run.search.design("found 1")
    assert opened.elements[0].part_number == bench.elements[0].part_number
    assert opened.elements[1].part_number == result.report.designs[0].parts[1].part_number
