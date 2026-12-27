"""The lens searches joined to the search window (#593): from the values of a form to a report, on
small tables of lenses, and the worker process that runs them."""

import json
import time
from dataclasses import replace

import pytest

from raycrafter.control import lens_search_jobs, lens_search_worker
from raycrafter.core import (
    collection_adapter,
    collection_growth,
    collection_results,
    lens_search,
    search_adapter,
    tube_lens_adapter,
)
from raycrafter.core.collection import compute_collection
from raycrafter.core.collection_scene import LensSlot
from raycrafter.core.design_summary import compute_design_summary
from raycrafter.core.search_forms import FREE_SPACE, ONTO_DETECTOR, PULSE, TUBE_LENS
from raycrafter.core.search_report import BOUGHT, SIMPLE, report_from_plain, report_to_plain
from raycrafter.core.tube_lens_search import find_tube_lenses
from tests.small_lens_table import small_catalog

TUBE = {"focal_mm": 200.0, "beam_mm": 20.0, "angle_deg": 3.0, "to_lens_mm": 150.0}


def tube_values(**changes) -> dict:
    form = tube_lens_adapter.joined_form()
    return {**form.starting_values(), **TUBE, "wavelengths": "980", **changes}


def never() -> bool:
    return False


@pytest.fixture
def few_tube_lenses(monkeypatch):
    """The small table in place of the catalogue, and a quicker search."""
    catalog = small_catalog()
    monkeypatch.setattr(
        tube_lens_adapter,
        "find_tube_lenses",
        lambda request, _catalog, *others: find_tube_lenses(request, catalog, *others),
    )
    monkeypatch.setattr(search_adapter, "load_catalog", lambda: catalog)
    monkeypatch.setitem(lens_search.REFINED, 3, 200)
    asked = tube_lens_adapter.request_of
    monkeypatch.setattr(
        tube_lens_adapter,
        "request_of",
        lambda values: replace(asked(values), designs=1, as_built_builds=10),
    )


@pytest.fixture
def few_collecting_lenses(monkeypatch):
    """A handful of lenses for each place, and fewer rays."""
    few = LensSlot(focal_length_range_mm=(15.0, 21.0), diameter_range_mm=(24.0, 25.6))
    asked = collection_adapter.scene_of

    def small_scene(values):
        scene = asked(values)
        parts = tuple(few if isinstance(part, LensSlot) else part for part in scene.parts)
        return replace(scene, parts=parts)

    monkeypatch.setattr(collection_adapter, "scene_of", small_scene)
    monkeypatch.setattr(collection_results, "TUNING_RAYS", 512)
    monkeypatch.setattr(collection_results, "LEADER_STARTS", 4)
    monkeypatch.setattr(collection_results, "LEADER_REFINED", 1)


def test_the_forms_have_only_the_rows_their_search_takes():
    tube = tube_lens_adapter.joined_form()
    assert not {FREE_SPACE, PULSE} & {row.key for row in tube.every_row}
    assert not {FREE_SPACE, PULSE} & set(tube.starting_values())
    light = collection_adapter.joined_form()
    assert not {"source", "coating", FREE_SPACE, PULSE} & {row.key for row in light.every_row}
    for form in (tube, light):
        values = form.starting_values()
        assert form.problem(values) == ("", "")
        assert form.asked(values) and form.outlook(values) and form.sketch(values)
        assert set(form.hints(values)) <= {row.key for row in form.every_row}


def test_a_tube_lens_search_from_values_to_report(few_tube_lenses):
    told = []
    result = tube_lens_adapter.run(tube_values(), told.append, never)
    report = result.report
    assert [each.fraction for each in told] == sorted(each.fraction for each in told)
    assert {each.stage for each in told} == set(range(len(told[-1].stages)))  # none was missed
    assert told[-1].best is not None and told[-1].best.low is not None  # judged as built
    assert not told[0].can_finish and told[-1].can_finish

    assert report.measure.name == "Strehl ratio when built"
    best = report.designs[0]
    assert best.tie_group == 1 and best.low <= best.value <= best.high
    assert not best.adjustments_known
    assert {each.kind for each in report.beside} <= {SIMPLE, BOUGHT}
    assert [each.lenses for each in report.lens_counts] == [1, 2, 3]
    assert set(result.benches) == {each.key for each in report.everything}
    plain = json.loads(json.dumps(report_to_plain(report)))
    assert json.loads(json.dumps(report_to_plain(report_from_plain(plain)))) == plain

    shown = compute_design_summary(result.benches[best.key]).effective_focal_length_mm
    facts = {fact.name: fact.value for fact in best.facts}
    assert facts["Focal length"] == f"{shown:.1f} mm"


def test_a_tube_lens_nothing_can_make_says_why_and_what_would_help(few_tube_lenses):
    wide = tube_lens_adapter.run(tube_values(beam_mm=80.0), lambda _news: None, never)
    assert not wide.benches and "wide enough" in wide.report.why_nothing
    short = tube_values(longest=60.0)
    report = tube_lens_adapter.run(short, lambda _news: None, never).report
    assert not report.designs and report.why_nothing
    rows = {row.key for row in tube_lens_adapter.joined_form().every_row}
    for each in (wide.report, report):
        assert each.try_instead and {key for key, _words in each.try_instead} <= rows


def test_a_light_search_from_values_to_report(few_collecting_lenses):
    told = []
    values = {**collection_adapter.joined_form().starting_values(), "edmund": False}
    result = collection_adapter.run(values, told.append, never)
    report = result.report
    assert [each.fraction for each in told] == sorted(each.fraction for each in told)
    assert {each.stage for each in told} == set(range(len(told[-1].stages)))
    best = report.designs[0]
    assert report.measure.mark == pytest.approx(94.5, abs=0.5)
    assert best.low <= best.value <= best.high < report.measure.mark
    facts = {fact.name: fact.value for fact in best.facts}
    whole = float(facts["Through the whole glass"].removesuffix(" %"))
    assert whole >= best.value - 0.1  # a mount can only take light away
    shown = 100.0 * compute_collection(result.benches[best.key]).delivered
    assert shown == pytest.approx(whole, abs=1.0)


def test_a_light_search_with_four_lenses_says_the_best_of_each_order(
    few_collecting_lenses, monkeypatch
):
    for name, less in (("WIDTH", 1), ("FIRST_PAIRS", 2), ("NEARER", (1.0,)), ("MOST_TRIALS", 100)):
        monkeypatch.setattr(collection_growth, name, less)
    told = []
    values = {**collection_adapter.joined_form().starting_values(), "edmund": False}
    result = collection_adapter.run({**values, "most_lenses": 4}, told.append, never)
    fractions = [each.fraction for each in told]
    assert fractions == sorted(fractions) and fractions[-1] <= 1.0
    assert told[-1].best is not None and len(told[-1].best.parts) == 4
    assert all(len(design.parts) == 4 for design in result.report.designs)
    orders = next(line for line in result.report.searched if line.startswith("Best of each order"))
    assert "2 lenses, C4W, 2 lenses" in orders and "3 lenses, C4W, 1 lens" in orders


def ended(run, within_s: float = 240.0):
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        report = run.report()
        if report is not None:
            return report
        time.sleep(0.05)
    raise AssertionError("the search did not end")


@pytest.fixture
def jobs():
    made = lens_search_jobs.LensSearchJobs()
    yield made
    made.close()


def test_every_joined_search_has_its_worker(jobs):
    keys = [search.form.key for search in lens_search_jobs.joined_searches(jobs)]
    assert keys == [TUBE_LENS, ONTO_DETECTOR]
    assert set(lens_search_worker.RUN) == set(keys)


def test_a_search_in_its_process_tells_how_far_it_is_and_brings_benches(jobs):
    tube = lens_search_jobs.joined_searches(jobs)[0]
    run = tube.start(tube_values(most_lenses=1, edmund=False))
    assert run.progress().fraction == 0.0 and run.progress().doing
    deadline = time.monotonic() + 240.0
    while run.progress().best is None and time.monotonic() < deadline:
        time.sleep(0.05)
    run.finish_now()  # to save time: before it is judged as built
    report = ended(run)
    assert report.measure.name and run.progress().stages and run.progress().best is not None
    for design in report.everything:
        assert len(tube.design(design.key).elements) == design.lens_count


def test_a_search_that_makes_no_sense_fails_with_its_reason(jobs):
    tube = lens_search_jobs.joined_searches(jobs)[0]
    with pytest.raises(RuntimeError, match="focal length"):
        ended(tube.start(tube_values(focal_mm=-5.0)))


def test_a_search_can_be_finished_early_or_cancelled(jobs):
    tube = lens_search_jobs.joined_searches(jobs)[0]
    run = tube.start(tube_values())
    run.finish_now()
    assert ended(run).stopped
    second = tube.start(tube_values())
    worker = jobs._jobs[second.job_id].worker
    second.cancel()
    assert not worker.is_running
    with pytest.raises(RuntimeError, match="cancelled"):
        second.report()
