"""The lens searches joined to the search window (#593): from the values of a form to a report, on
small tables of lenses, and the worker process that runs them."""

import json
import math
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from raycrafter.control import lens_search_jobs, lens_search_worker
from raycrafter.core import (
    adjustments,
    collection_adapter,
    collection_growth,
    collection_results,
    expander_adapter,
    lens_search,
    lens_swap_adapter,
    scan_lens_adapter,
    scan_relay_adapter,
    search_adapter,
    search_finish,
    search_forms,
    strehl_adapter,
    tube_lens_adapter,
)
from raycrafter.core.adjustments import CENTRING, GAP
from raycrafter.core.collection import compute_collection
from raycrafter.core.collection_scene import (
    BEFORE_CUBES,
    BEFORE_DETECTOR,
    BEHIND_CUBES,
    FREE_PLACES,
    LensSlot,
    check_scene,
    recipe_a,
    scene_from_plain,
    scene_to_plain,
)
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.design_summary import compute_design_summary
from raycrafter.core.detector_parts import detector_parts
from raycrafter.core.dispersion import compute_dispersion
from raycrafter.core.expander_search import find_beam_expanders
from raycrafter.core.fast_trace import Light
from raycrafter.core.model import OpticalModel
from raycrafter.core.scan_lens_search import find_scan_lenses
from raycrafter.core.search_curve import ANGLES, finer, strehl_by_angle
from raycrafter.core.search_form import AT_LEAST, EXACTLY
from raycrafter.core.search_forms import (
    BETTER_LENS,
    EXPANDER,
    FREE_SPACE,
    MIRROR_RELAY,
    ONTO_DETECTOR,
    PHANTOM_INTO_GUIDE,
    PHANTOM_PATH,
    PULSE,
    SCAN_AND_TUBE,
    SCAN_LENS,
    TUBE_LENS,
)
from raycrafter.core.search_objective import AS_ANGLE
from raycrafter.core.search_report import (
    BOUGHT,
    SIMPLE,
    Measure,
    design_figures,
    practice_words,
    report_from_plain,
    report_to_plain,
)
from raycrafter.core.searched_design import AsBuilt, PlacedPart, build_design, measure
from raycrafter.core.source_forms import COLLIMATOR, IMAGING
from raycrafter.core.state import OpticalState, PlacedCubeSection, PlacedLens
from raycrafter.core.transmission import compute_transmission
from raycrafter.core.tube_lens_search import find_tube_lenses
from raycrafter.lenscatalog.vendors import load_catalog
from tests.small_expander_table import small_expander_catalog
from tests.small_lens_table import small_catalog
from tests.small_scan_lens_table import small_scan_catalog

TUBE = {"focal_mm": 200.0, "beam_mm": 20.0, "angle_deg": 3.0, "to_lens_mm": 150.0}
TUBE |= {"to_lens_how": EXACTLY, "angle_how": AS_ANGLE}


def tube_values(**changes) -> dict:
    form = tube_lens_adapter.joined_form()
    return {**form.starting_values(), **TUBE, "from_nm": 980.0, "to_nm": 980.0, **changes}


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

    def small_scene(values, source=None):
        scene = asked(values, source)
        parts = tuple(few if isinstance(part, LensSlot) else part for part in scene.parts)
        return replace(scene, parts=parts)

    monkeypatch.setattr(collection_adapter, "scene_of", small_scene)
    monkeypatch.setattr(collection_results, "TUNING_RAYS", 512)
    monkeypatch.setattr(collection_results, "LEADER_STARTS", 4)
    monkeypatch.setattr(collection_results, "LEADER_REFINED", 1)


def test_the_forms_have_only_the_rows_their_search_takes():
    tube = tube_lens_adapter.joined_form()
    scan, expander = scan_lens_adapter.joined_form(), expander_adapter.joined_form()
    for form in (tube, scan, expander):
        assert {FREE_SPACE, PULSE} <= {row.key for row in form.every_row}
    assert "free_where" not in expander.starting_values()  # elsewhere its light is parallel
    light = collection_adapter.joined_form()
    assert not {"coating", PULSE} & {row.key for row in light.every_row}
    for form in (tube, scan, expander, light):
        values = form.starting_values()
        assert form.problem(values) == ("", "")
        assert form.asked(values) and form.outlook(values) and form.sketch(values)
        assert set(form.hints(values)) <= {row.key for row in form.every_row}


def test_a_tube_lens_search_from_values_to_report(few_tube_lenses):
    told = []
    values = tube_values(to_lens_how=AT_LEAST, to_lens_mm=100.0)  # the search chooses from there
    result = tube_lens_adapter.run(values, told.append, never)
    report = result.report
    stands = next(
        each for each in report.designs[0].facts if each.name == "Objective to first lens"
    )
    distance = stands.value.split()[0]
    assert 100.0 <= float(distance) <= 300.0 and stands.detail
    # One, two and three lenses are compared at one distance, which need not suit one lens best
    assert f"All with the first lens {distance} mm from the objective" in report.summary
    assert [each.fraction for each in told] == sorted(each.fraction for each in told)
    assert {each.stage for each in told} == set(range(len(told[-1].stages)))  # none was missed
    assert told[-1].best is not None and told[-1].best.low is not None  # judged as built
    assert not told[0].can_finish and told[-1].can_finish

    best, measure = report.designs[0], report.measure
    assert measure.name == "Strehl ratio" and measure.in_practice
    assert [where for where, _value in best.places] in (
        ["middle", "edge"],
        ["middle", "half way", "edge"],
    )
    figures = " \u00b7 ".join(f"{value:.2f} {where}" for where, value in best.places)
    assert design_figures(measure, best) == figures
    assert practice_words(measure, best) == f"{best.value:.2f} in practice"
    assert report.order_words.startswith("In order of the Strehl ratio in practice")
    assert "Tolerancing the best designs" in told[-1].stages
    assert "built" not in report.summary and "worst place" in report.order_words
    assert best.tie_group == 1 and best.low <= best.value <= best.high
    assert best.adjustments_known and best.advice and report.summary
    assert {each.kind for each in report.beside} <= {SIMPLE, BOUGHT}
    assert [each.lenses for each in report.lens_counts] == [1, 2, 3]
    assert set(result.benches) == {each.key for each in report.everything}
    plain = json.loads(json.dumps(report_to_plain(report)))
    assert json.loads(json.dumps(report_to_plain(report_from_plain(plain)))) == plain

    shown = compute_design_summary(result.benches[best.key]).effective_focal_length_mm
    facts = {fact.name: fact.value for fact in best.facts}
    assert facts["Focal length"] == f"{shown:.1f} mm"
    assert "Strehl ratio of the design" not in facts  # the curve has it
    # The bench opens at the colour the window's figures are for, and shows the same
    bench = result.benches[best.key]
    middle = bench.fields[bench.selected_field_index]
    colours = sorted({light.wavelength_nm for light in bench.fields})
    middle_nm = colours[len(colours) // 2]
    assert middle.wavelength_nm == middle_nm and middle.angle_deg == 0.0
    stretched = facts["Stretches pulses by"].replace(",", "")
    assert stretched == f"{compute_dispersion(bench).gdd_fs2:.0f} fs\u00b2 at {middle_nm:g} nm"
    share, _per_cent, *colour = facts["Light lost"].split()
    assert len(colour) == (3 if len(colours) > 1 else 0)  # "at 450 nm"
    lost_at_nm = float(colour[1]) if colour else middle_nm
    passed = compute_transmission(with_colour(bench, lost_at_nm)).glass_and_coatings
    assert float(share) == pytest.approx(100.0 * (1.0 - passed), abs=0.6)
    check_curve(best, result.benches[best.key])


def with_colour(bench, wavelength_nm):
    """The bench with its light on the axis at that wavelength selected."""
    chosen = next(
        number
        for number, light in enumerate(bench.fields)
        if light.wavelength_nm == wavelength_nm and light.angle_deg == 0.0
    )
    return replace(bench, selected_field_index=chosen)


def check_curve(design, bench):
    """What the report knows of the angles, and that the finer curve goes through it."""
    curve = design.curve
    assert [each.at for each in curve.points] == [0.0, 1.5, 3.0] and curve.can_be_finer
    ends = (curve.points[0].design, curve.points[-1].design)
    assert ends == (design.places[0][1], design.places[-1][1])
    # Each build's worst place is the figure of the list, so no place alone has a lower one
    assert design.value <= min(each.practice for each in curve.points) + 1e-9
    assert all(each.low <= each.practice <= each.high for each in curve.points)
    points = strehl_by_angle(bench, 3.0)
    joined = finer(curve, points)
    assert len(joined.points) == ANGLES and not joined.can_be_finer
    for known, number in zip(curve.points, (0, 6, 12), strict=True):
        assert points[number].design == pytest.approx(known.design, abs=0.01)
        assert joined.points[number].design == known.design
        assert joined.points[number].practice == known.practice
    rows = [each.place_mm for each in joined.points if each.place_mm is not None]
    assert rows == pytest.approx([200.0 * math.tan(math.radians(0.75 * n)) for n in range(5)], 0.03)


@pytest.mark.parametrize(
    "angle_deg, edge", [(1.0, (0.65, 0.78)), (2.0, (0.0, 0.15)), (3.0, (0.0, 0.04))]
)
def test_one_achromat_is_sharp_in_the_middle_and_blurred_at_the_edge(angle_deg, edge):
    """The operator's AC508-200-A looked like a fault with one figure for both: focused on the
    axis it is nearly perfect there, and the edge of the image is far out of focus."""
    light = Light(semi_diameter_mm=10.0, field_deg=angle_deg, wavelengths_nm=(555.0,))
    catalog = load_catalog()
    part = PlacedPart("Thorlabs", "AC508-200-A")
    model = OpticalModel(catalog, empty=True)
    model.state = build_design(catalog, [part], [], 150.0, light, 190.0)
    model.autofocus(move_source=False)
    strehl = measure(model.state, light, catalog).strehl
    assert strehl[0] == pytest.approx(0.996, abs=0.003)
    assert edge[0] <= strehl[-1] <= edge[1]


def test_a_tube_lens_nothing_can_make_says_why_and_what_would_help(few_tube_lenses):
    wide = tube_lens_adapter.run(tube_values(beam_mm=80.0), lambda _news: None, never)
    assert not wide.benches and "wide enough" in wide.report.why_nothing
    short = tube_values(longest=60.0)
    report = tube_lens_adapter.run(short, lambda _news: None, never).report
    assert not report.designs and report.why_nothing
    rows = {row.key for row in tube_lens_adapter.joined_form().every_row}
    for each in (wide.report, report):
        assert each.try_instead and {key for key, _words in each.try_instead} <= rows


def few_lenses(monkeypatch, adapter, name, find, catalog) -> None:
    """A small table in place of the catalogue for one adapter, and few designs and builds."""
    monkeypatch.setattr(
        adapter, name, lambda request, _catalog, *others: find(request, catalog, *others)
    )
    asked = adapter.request_of
    monkeypatch.setattr(
        adapter,
        "request_of",
        lambda values: replace(asked(values), designs=1, as_built_builds=10),
    )


def assert_told_in_order(told, report) -> None:
    fractions = [each.fraction for each in told]
    assert fractions == sorted(fractions) and 0.0 <= fractions[0] and fractions[-1] <= 1.0001
    assert {each.stage for each in told} == set(range(len(told[-1].stages)))  # none was missed
    assert told[-1].best is not None and told[-1].best.low is not None  # judged as built
    plain = json.loads(json.dumps(report_to_plain(report)))
    assert json.loads(json.dumps(report_to_plain(report_from_plain(plain)))) == plain


def test_a_beam_expander_search_from_values_to_report(monkeypatch):
    catalog = small_expander_catalog()
    few_lenses(monkeypatch, expander_adapter, "find_beam_expanders", find_beam_expanders, catalog)
    told = []
    limits = {FREE_SPACE: True, "free_mm": 20.0, PULSE: True}
    values = {**expander_adapter.joined_form().starting_values(), **limits}
    values |= {"in_mm": 4.0, "out_mm": 12.0, "from_nm": 980.0, "to_nm": 980.0}
    result = expander_adapter.run(values, told.append, never)
    report = result.report
    assert_told_in_order(told, report)
    best = report.designs[0]
    assert best.low <= best.value <= best.high and best.drawing.image is None
    assert len(best.lengths) == best.lens_count - 1 and best.parts[-1].gap_after_mm is None
    facts = {fact.name: fact.value for fact in best.facts}
    shown = compute_collimation(result.benches[best.key])
    assert facts["Beam out"] == f"{shown.output_diameter_mm:.2f} mm"
    assert float(facts["Free space"].removesuffix(" mm")) >= 20.0
    assert float(facts["Pulses behind"].removesuffix(" fs")) <= 120.0
    assert [each.lenses for each in report.lens_counts] == [2]  # one cannot expand a beam


def test_a_limit_nothing_can_keep_is_named(monkeypatch):
    catalog = small_expander_catalog()
    few_lenses(monkeypatch, expander_adapter, "find_beam_expanders", find_beam_expanders, catalog)
    values = {**expander_adapter.joined_form().starting_values(), "in_mm": 4.0, "out_mm": 12.0}
    values |= {FREE_SPACE: True, "free_mm": 190.0, "from_nm": 980.0, "to_nm": 980.0}
    report = expander_adapter.run(values, lambda _news: None, never).report
    assert not report.designs and "not 190 mm" in report.why_nothing
    assert report.try_instead[0][0] == FREE_SPACE
    refused = {**values, "free_mm": 250.0}
    assert expander_adapter.joined_form().problem(refused)[0] == FREE_SPACE


def test_a_scan_lens_search_from_values_to_report(monkeypatch):
    few_lenses(
        monkeypatch, scan_lens_adapter, "find_scan_lenses", find_scan_lenses, small_scan_catalog()
    )
    told = []
    form = scan_lens_adapter.joined_form()
    values = {**form.starting_values(), "to_lens_mm": 18.0, "from_nm": 980.0, "to_nm": 980.0}
    result = scan_lens_adapter.run(values, told.append, never)
    report = result.report
    assert_told_in_order(told, report)
    assert {each.kind for each in report.beside} == {SIMPLE, BOUGHT}
    # The SL50-2P2's own file ends at 11.5 degrees: its figure at 13 is marked wherever it stands
    (bought,) = [each for each in report.beside if each.kind == BOUGHT]
    assert bought.doubt == "beyond the maker's data (11.5\u00b0)"
    assert bought.doubt in practice_words(report.measure, bought)
    assert not any(each.doubt for each in report.everything if each is not bought)
    best = report.designs[0]
    facts = {fact.name: fact.value for fact in best.facts}
    summary = compute_design_summary(result.benches[best.key])
    assert facts["Focal length"] == f"{summary.effective_focal_length_mm:.1f} mm"
    assert float(facts["Scanner to first lens"].removesuffix(" mm")) >= 18.0
    assert float(facts["Telecentric to within"].removesuffix("\u00b0")) >= 0.0
    heading, words = form.outlook(values)[0]
    assert heading == "Telecentric, to within 1\u00b0"
    assert "a right angle at every scan angle" in words and "tube lens" in words
    assert form.problem({**values, "angle_deg": 20.0})[0] == "angle"  # more than the scanner turns
    assert "too wide" in form.hints({**values, "beam_mm": 9.0})["beam"]
    assert form.hints({**values, "beam_mm": 4.0})["beam"].startswith("fill 73 %, power ")
    assert form.hints({**values, "scanner": ""}).get("beam") is None  # nothing to fill
    assert "fill 73 %" in form.asked({**values, "beam_mm": 4.0})


def test_a_light_search_from_values_to_report(few_collecting_lenses):
    told = []
    start = collection_adapter.joined_form().starting_values()
    values = {**start, "edmund": False, "most_lenses": 3}
    result = collection_adapter.run(values, told.append, never)
    report = result.report
    assert [each.fraction for each in told] == sorted(each.fraction for each in told)
    assert {each.stage for each in told} == set(range(len(told[-1].stages)))
    best = report.designs[0]
    assert report.measure.mark == pytest.approx(100.0, abs=0.5)  # its window lets a little more in
    assert best.low <= best.value <= best.high < report.measure.mark
    facts = {fact.name: fact.value for fact in best.facts}
    whole = float(facts["As the bench shows it"].removesuffix(" %"))
    assert whole >= best.value - 0.1  # a mount can only take light away
    shown = 100.0 * compute_collection(result.benches[best.key]).delivered
    assert shown == pytest.approx(whole, abs=1.0)
    assert not any("element" in note for each in report.everything for note in each.notes)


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
    counts = [row.lenses for row in result.report.lens_counts]
    assert counts == [2, 3, 4] == sorted({len(design.parts) for design in result.report.designs})
    assert "dding a third" in result.report.summary and "Best design" in result.report.summary
    orders = next(line for line in result.report.searched if line.startswith("Best of each order"))
    assert "2 lenses, DFM1/M, 2 lenses" in orders and "3 lenses, DFM1/M, 1 lens" in orders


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
    keys = [search.form.key for search in lens_search_jobs.joined_searches(jobs, OpticalState)]
    assert keys == [
        TUBE_LENS,
        SCAN_LENS,
        EXPANDER,
        SCAN_AND_TUBE,
        MIRROR_RELAY,
        PHANTOM_PATH,
        PHANTOM_INTO_GUIDE,
        ONTO_DETECTOR,
        COLLIMATOR,
        IMAGING,
    ]
    assert set(lens_search_worker.RUN) == set(keys) - {PHANTOM_PATH, PHANTOM_INTO_GUIDE}
    assert set(lens_search_worker.RUN_ON_BENCH) == {PHANTOM_PATH, PHANTOM_INTO_GUIDE, BETTER_LENS}


def test_a_search_in_its_process_tells_how_far_it_is_and_brings_benches(jobs):
    tube = lens_search_jobs.joined_searches(jobs, OpticalState)[0]
    run = tube.start(tube_values(most_lenses=1, edmund=False))
    assert run.progress().fraction == 0.0 and run.progress().doing
    deadline = time.monotonic() + 240.0
    while run.progress().best is None and time.monotonic() < deadline:
        time.sleep(0.05)
    run.finish_now()  # to save time: before it is judged as built
    report = ended(run)
    assert report.measure.name and run.progress().stages and run.progress().best is not None
    for design in report.everything:
        assert len(run.search.design(design.key).elements) == design.lens_count
    asked = run.search.curve(report.designs[0])
    deadline = time.monotonic() + 120.0
    while (curve := asked.curve()) is None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert curve is not None and len(curve.points) == ANGLES


def test_a_search_that_makes_no_sense_fails_with_its_reason(jobs):
    tube = lens_search_jobs.joined_searches(jobs, OpticalState)[0]
    with pytest.raises(RuntimeError, match="focal length"):
        ended(tube.start(tube_values(focal_mm=-5.0)))


def test_a_search_can_be_finished_early_or_cancelled(jobs):
    tube = lens_search_jobs.joined_searches(jobs, OpticalState)[0]
    run = tube.start(tube_values())
    run.finish_now()
    assert ended(run).stopped
    second = tube.start(tube_values())
    worker = jobs._jobs[second.job_id].worker
    second.cancel()
    assert not worker.is_running
    with pytest.raises(RuntimeError, match="cancelled"):
        second.report()


def test_the_longest_design_follows_the_cubes_and_must_hold_them():
    form = collection_adapter.joined_form()
    start = form.starting_values()
    assert start["cube"] == "DFM1/M" and start["longest"] == 200.0
    box = next(box for row in form.more for box in row.boxes if box.key == "longest")
    two_large = {**start, "cubes": 2, "cube": "DFM2"}
    taken = sum(collection_adapter.cubes_mm(two_large))
    assert box.follows(two_large) == pytest.approx(taken + 150.0, abs=5.0)
    assert f"the cubes take {taken:.0f} mm" in form.hints(two_large)["longest"]
    assert form.problem({**two_large, "longest": taken})[0] == "longest"
    assert form.problem({**two_large, "longest": box.follows(two_large)}) == ("", "")


def an_adjustment(kind, number, before, after):
    return adjustments.Adjustment(
        what=f"{kind} {number}",
        kind=kind,
        number=number,
        travel_mm=1.0,
        shorter_mm=1.0,
        precision_mm=0.1,
        strehl_before=before,
        strehl_with=after,
        low_strehl_with=after,
        gain=after - before,
        gain_error=0.001,
        scale_change_percent=0.0,
    )


@pytest.mark.parametrize(
    "set_gap, first, before, after, said",
    [
        (2, (CENTRING, 1), 0.78, 0.82, " The 0.79 above has the second gap set instead."),
        (2, (GAP, 2), 0.75, 0.79, " The 0.79 above has it set already."),
        (None, (CENTRING, 1), 0.79, 0.83, ""),
    ],
)
def test_what_an_adjustment_wins_is_told_apart_from_the_figure_of_the_list(
    set_gap, first, before, after, said
):
    """The advice has builds of its own; where it means the same thing it has the list's number."""
    built = AsBuilt(0.79, 0.01, 0.7, 0.85, 0.5, 0.85, 60, [980.0], set_gap is not None, set_gap)
    advice = adjustments.AdjustmentAdvice(
        "", "the camera", 1.0, 0.01, 0.78, 0.7, [an_adjustment(*first, 0.78, 0.82)], [], [], 0.0,
        300, 6, 0.0,
    )  # fmt: skip
    advice = adjustments.beside_as_built(advice, 0.79, 0.7, built.adjusted_gap)
    (told,) = strehl_adapter._adjustments(advice, built, True, set_gap)
    assert told.gain == (
        f"With only the focus set, {before} in practice; with this too, {after}." + said
    )
    if before != 0.78:  # the sentence for scripts is written again with the numbers
        assert f"{before} \u2192 {after}" in advice.advice
        lows = (advice.low_strehl_focus_only, advice.needed[0].low_strehl_with)
        assert any(low == pytest.approx(0.7) for low in lows)
    else:
        assert advice.advice.endswith(
            "(The 0.79 it is ranked by is with the second gap set in each build too.)"
        )


def test_a_gap_that_is_set_in_the_list_but_not_worth_it_is_told():
    """Then the advice says that the focus is enough, and the list's figure is with the gap set."""
    built = AsBuilt(0.79, 0.01, 0.7, 0.85, 0.5, 0.85, 60, [980.0], True, 1)
    advice = adjustments.AdjustmentAdvice(
        "", "the camera", 1.0, 0.01, 0.78, 0.7, [], [], [1], 0.012, 300, 6, 0.0
    )
    *_, told = strehl_adapter._advice(advice, built, "the camera", 1)
    assert told == (
        "The 0.79 above is with the first gap set too. With only the focus set, 0.78 in practice."
    )


@pytest.mark.parametrize("has_image", [True, False])
def test_the_advice_starts_from_the_number_of_the_list(has_image):
    """With a beam expander too, whose builds name the gap that makes the light parallel."""
    gap = None if has_image else 1
    built = AsBuilt(0.79, 0.01, 0.71, 0.85, 0.5, 0.85, 60, [980.0], gap is not None, gap)
    design = SimpleNamespace(name="A + B", measures=SimpleNamespace(as_built=built), notes=[])
    needed = [an_adjustment(CENTRING, 1, 0.77, 0.82)]
    advice = adjustments.AdjustmentAdvice(
        "", "the camera", 1.0, 0.01, 0.77, 0.7, needed, [], [], 0.0, 300, 6, 0.0
    )
    covered: list[str] = []
    stopped = search_finish.advise_designs(
        [design], lambda *_: advice, (True, True), covered, lambda *_: None, never, has_image
    )
    assert not stopped and design.notes == []
    found = design.adjustments
    assert (found.strehl_focus_only, found.low_strehl_focus_only) == pytest.approx((0.79, 0.71))
    assert found.needed[0].strehl_before == pytest.approx(0.79)
    assert found.strehl_with_all == pytest.approx(0.84)


def test_the_time_of_two_lenses_without_cubes_is_mostly_the_search_itself():
    """Hardly a pair is ruled out there: at the shares with a cube, "nearly done" stood for
    minutes."""
    values = collection_adapter.joined_form().starting_values()
    search = collection_adapter.SEARCH
    for cubes, share in ((0, 0.52), (1, 0.05)):
        scene = collection_adapter.scene_of({**values, "most_lenses": 2, "cubes": cubes})
        told = []
        progress = collection_adapter._Progress(scene, told.append)
        progress.search(0.25, "10 pairs tried")
        progress.search(1.0, "20 pairs tried")
        assert {each.stage for each in told} == {search}
        assert told[1].fraction - told[0].fraction == pytest.approx(share, abs=0.01)


def test_a_light_form_without_cubes_asks_for_no_cube_and_says_so():
    form = collection_adapter.joined_form()
    values = {**form.starting_values(), "cubes": 0}
    box = next(box for row in form.every_row for box in row.boxes if box.key == "cube")
    assert box.shown is not None and not box.shown(values) and box.shown({**values, "cubes": 1})
    assert "no cube" in form.asked(values)


def test_the_beam_expander_s_rows_are_the_beam_in_and_the_beam_out():
    names = {row.key: row.name for row in search_forms.expander_form().every_row}
    assert names["in"] == "Beam in" and names["out"] == "Beam out"


@pytest.mark.parametrize("where", FREE_PLACES)
def test_a_light_search_keeps_a_space_free(few_collecting_lenses, where):
    start = collection_adapter.joined_form().starting_values()
    values = {**start, "edmund": False, "most_lenses": 3, "detector": "PMT5101/M"}
    values |= {FREE_SPACE: True, "free_mm": 20.0, "free_where": where}
    values["longest"] = collection_adapter.usual_length_mm(values)
    result = collection_adapter.run(values, lambda _news: None, never)
    assert result.report.designs and any(
        "20 mm are kept free" in line for line in result.report.left_out
    )
    housing_mm = detector_parts()["PMT5101/M"].active_depth_mm
    for design in result.report.designs:
        elements = result.benches[design.key].elements
        cubes = [each for each in elements if isinstance(each, PlacedCubeSection)]
        lenses = [each for each in elements if isinstance(each, PlacedLens)]
        before = [lens for lens in lenses if lens.z < cubes[0].z]
        behind = [lens for lens in lenses if lens.z > cubes[-1].z]
        air_mm = {
            BEFORE_CUBES: cubes[0].z - before[-1].back_z,
            BEHIND_CUBES: behind[0].z - cubes[-1].back_z,
            BEFORE_DETECTOR: result.benches[design.key].image_z - lenses[-1].back_z - housing_mm,
        }
        assert air_mm[where] >= 20.0 - 0.01  # the middle of the glass, or its rim, is further in
        if where != BEFORE_DETECTOR:  # and only there
            assert air_mm[BEFORE_DETECTOR] < 20.0


def test_a_space_next_to_a_cube_needs_one():
    form = collection_adapter.joined_form()
    values = {**form.starting_values(), "cubes": 0, FREE_SPACE: True, "free_where": BEFORE_CUBES}
    assert form.problem(values)[0] == FREE_SPACE
    assert form.sketch(values).spans  # it is drawn all the same
    scene = recipe_a(cubes=0, free_space_mm=5.0, free_space_at=BEHIND_CUBES)
    with pytest.raises(ValueError, match="no cube"):
        check_scene(scene)
    with pytest.raises(ValueError, match="kept free at one of"):
        check_scene(recipe_a(free_space_mm=5.0, free_space_at="somewhere"))
    assert scene_from_plain(scene_to_plain(scene)) == scene


def test_every_step_of_the_progress_pages_says_what_is_being_done():
    steps = [
        *strehl_adapter.STAGE_NAMES.values(),
        *collection_adapter.STAGES,
        *(name for _start, name in lens_swap_adapter.STAGES),
        *scan_relay_adapter.NAMES.values(),
        *scan_relay_adapter.MIRROR_NAMES.values(),
    ]
    assert not [step for step in steps if not step.split()[0].endswith("ing")]


def test_a_limit_of_all_the_light_is_not_drawn():
    """Rob: "the most that fits: 100 %" says nothing."""
    measure = Measure("Light", "", 50.0, 100.0, 0, " %", mark=99.7)
    assert measure.limit is None and replace(measure, mark=94.0).limit == 94.0
