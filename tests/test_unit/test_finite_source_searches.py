"""The searches for light from a finite distance (#618): lenses that collimate a source, and lenses that
image an object. Checked against the lens equation and against RayCrafter's own analyses."""

import itertools
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import (
    collimator_adapter,
    fast_trace,
    imaging_adapter,
    imaging_search,
    imaging_task,
    lens_search,
)
from raycrafter.core.adjustments import CENTRING, GAP, Adjustment, AdjustmentAdvice, travel_words
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.design_summary import compute_design_summary
from raycrafter.core.imaging_request import ImagingRequest, checked_imaging
from raycrafter.core.imaging_search import (
    find_imaging_lenses,
    imaging_light,
    with_object_points,
)
from raycrafter.core.lens_shapes import LensShapeTable, lens_shape_table
from raycrafter.core.model import OpticalModel
from raycrafter.core.oriented_lenses import lenses_for_search
from raycrafter.core.own_design import IDEAL_BEHIND, own_lenses
from raycrafter.core.own_design_adapter import judge
from raycrafter.core.own_design_judged import collimator_judged, imaging_judged
from raycrafter.core.searched_design import as_built
from raycrafter.core.source_forms import (
    COLLIMATOR,
    IMAGING,
    NA,
    SOURCE_MM,
    collimator_form,
    imaging_form,
    is_wide,
)
from raycrafter.core.tube_lens_request import checked
from raycrafter.core.tube_lens_search import _lenses_for
from raycrafter.core.turned_design import adjustments_turned
from raycrafter.core.wavefront_results import compute_psf
from raycrafter.lenscatalog.catalog import LensCatalog
from raycrafter.lenscatalog.vendors import load_catalog
from tests.small_lens_table import NEAR_INFRARED_NM, small_catalog

VISIBLE_NM = (500.0, 550.0, 600.0)
ASKED = ImagingRequest(
    2.0, 0.05, 1.0, NEAR_INFRARED_NM, longest_mm=1100.0, designs=3, as_built=False
)


def two_lenses(gap_mm: float = 20.0) -> OpticalModel:
    """An achromat turned round and another behind it."""
    model = OpticalModel(load_catalog(), empty=True)
    model.add_lens("AC254-100-A")
    model.flip_lens(0)
    model.add_lens("AC254-150-A")
    model.set_gap(0, gap_mm)
    return model


# ----------------------------------------------------------------- the fast code


def test_the_fast_rays_from_object_points_have_the_wavefronts_of_the_bench():
    parts = ("AC254-100-A", "AC254-150-A")
    lenses = lenses_for_search(
        lens_shape_table(),
        VISIBLE_NM,
        lambda entry: None if entry.part_number in parts else "another",
        2.0,
        False,
        None,
        too_narrow="too narrow",
    )
    oriented = lenses.oriented
    named = [
        (lenses.parts[shape].part_number, bool(turned))
        for shape, turned in zip(oriented.shape_index, oriented.reversed, strict=True)
    ]
    pair = np.array([[named.index((parts[0], True)), named.index((parts[1], False))]])
    light = fast_trace.PointLight(
        1.0, 1.0, VISIBLE_NM, True, (0.0, 0.5, 1.0), numerical_aperture=0.08, object_half_mm=3.0
    )
    distance_mm = np.array([95.0])
    traced = fast_trace.trace(oriented, pair, np.array([[20.0]]), distance_mm, light)

    state = with_object_points(two_lenses().state, light)
    state.source_gap_locked = False
    state.source_z = state.elements[0].z - 95.0
    state.image_z = state.elements[-1].back_z + float(traced.focus_mm[0])
    on_bench = [
        compute_psf(replace(state, selected_field_index=number), with_picture=False)
        for number in range(len(state.fields))
    ]
    waves = [psf.rms_wavefront_waves for psf in on_bench]
    assert np.ravel(traced.rms_waves[0]) == pytest.approx(waves, abs=0.005)
    # The sums of the third order rank by nearly the same figure
    sums = fast_trace.third_order(oriented, pair, np.array([[20.0]]), distance_mm, light)
    assert float(sums.merit[0]) == pytest.approx(float(traced.merit[0]), rel=0.15)


# --------------------------------------------------------------------- imaging


@pytest.fixture(scope="module")
def imaged():
    return find_imaging_lenses(ASKED, small_catalog())


def test_every_design_has_the_magnification_and_the_room(imaged):
    assert imaged.designs
    for design in imaged.designs:
        state = design.state
        object_mm = state.elements[0].z - state.source_z
        assert object_mm == pytest.approx(design.pupil_distance_mm)
        assert object_mm + design.measures.length_mm <= ASKED.longest_mm + 1.0
        # By the chief rays of a small object, whose image is upside down
        small = replace(checked_imaging(ASKED), object_mm=0.02)
        bench = with_object_points(replace(state), imaging_light(small))
        chief = compute_design_summary(bench).chief_ray_image_mm
        assert bench.fields[-1].height_y_mm == pytest.approx(-0.01)
        # The best focus of a lens with spherical aberration is a little off the paraxial one
        assert chief[-2][1] / 0.01 == pytest.approx(1.0, abs=0.015)


def test_one_lens_at_1_to_1_stands_two_focal_lengths_from_object_and_image():
    found = find_imaging_lenses(replace(ASKED, most_lenses=1), small_catalog())
    single = found.designs[0]
    focal_mm = single.measures.focal_length_mm
    whole_mm = single.pupil_distance_mm + single.measures.length_mm
    # The principal planes of a thick lens lie a few millimetres apart
    assert 4.0 * focal_mm < whole_mm < 4.0 * focal_mm + 8.0


def test_a_second_lens_is_no_worse_and_the_numbers_of_lenses_are_compared(imaged):
    rows = {row.lenses: row for row in imaged.by_lens_count}
    assert {count for count, row in rows.items() if row.searched} == {1, 2}
    assert imaged.lens_count_advice
    assert any("have the magnification" in line for line in imaged.covered)


def test_a_point_is_imaged_on_the_axis_alone():
    found = find_imaging_lenses(
        replace(ASKED, object_mm=0.0, magnification=2.0, most_lenses=1), small_catalog()
    )
    best = found.designs[0]
    assert len(best.measures.strehl) == 1
    values = {**imaging_form().starting_values(), "object_mm": 0.0, "magnification": 2.0}
    reporter = imaging_adapter.reporter_of(checked_imaging(imaging_adapter.request_of(values)))
    shown = reporter.design(best, "found 1", "found", 1, False)
    assert shown.curve is None and shown.places[0][0] == ""
    assert "Magnification" not in {fact.name for fact in shown.facts}


@pytest.mark.parametrize(
    ("changes", "words"),
    [
        ({"numerical_aperture": 0.0}, "NA"),
        ({"numerical_aperture": 0.5, "magnification": 0.4}, "above 1"),
        ({"magnification": -1.0}, "magnification"),
        ({"longest_mm": 15.0}, "room"),
        ({"most_lenses": 4}, "from 1 to 3"),
        ({"free_space_mm": 20.0, "most_lenses": 1}, "at least 2"),
        ({"free_space_mm": 20.0, "free_space_at": "before"}, "between the lenses"),
        ({"object_mm": -1.0}, "width of the object"),
    ],
)
def test_what_makes_no_sense_is_refused(changes, words):
    with pytest.raises(ValueError, match=words):
        checked_imaging(replace(ASKED, **changes))


def test_a_checked_request_can_be_checked_again():
    once = checked_imaging(ASKED)
    assert checked_imaging(once) == once


def test_a_space_between_the_lenses_is_kept():
    found = find_imaging_lenses(replace(ASKED, free_space_mm=60.0), small_catalog())
    assert found.designs
    for design in found.designs:
        assert design.space_and_pulse.free_between_mm[0] >= 60.0 - 1e-3


# ----------------------------------------------------------------- a source collimated


def collimator_values(**changes) -> dict:
    asked = {
        NA: 0.05,
        "beam_mm": 20.0,
        "from_nm": 980.0,
        "to_nm": 980.0,
        "longest": 300.0,
        "most_lenses": 1,
    }
    return {**collimator_form().starting_values(), **asked, **changes}


def test_a_collimator_found_makes_the_light_of_its_source_parallel():
    result = collimator_adapter.find_turned(
        collimator_values(),
        {"designs": 2, "as_built": False},
        (300.0, 5.0),
        small_catalog(),
    )
    for design in result.designs:
        light = compute_collimation(design.state)
        assert light.divergence_urad < light.diffraction_angle_urad
        assert light.output_diameter_mm == pytest.approx(20.0, rel=0.06)
        assert design.state.elements[0].part_number == design.parts[0].part_number
        assert design.state.source_z < design.state.elements[0].z


def test_the_names_and_the_advice_are_in_the_order_on_the_bench():
    assert collimator_adapter.turned_name("A + B (turned round)") == "B + A (turned round)"
    assert collimator_adapter.turned_name("") == ""
    result = collimator_adapter.find_turned(
        collimator_values(most_lenses=2),
        {"designs": 3, "as_built": False},
        (300.0, 5.0),
        small_catalog(),
    )
    names = {design.name for design in result.designs}
    named = [row.name for row in result.by_lens_count if row.position]
    assert named and set(named) <= names
    assert any(result.lens_count_advice.endswith(f": {name}.") for name in named)


def test_the_best_with_each_number_of_lenses_is_listed_for_a_wide_source(monkeypatch):
    values = collimator_values(**{SOURCE_MM: 1.0})
    found = collimator_adapter.find_turned(
        values, {"as_built": False}, (300.0, 5.0), small_catalog()
    )
    assert not any("bought" in line for line in found.covered)
    single = found.designs[0]
    part = single.parts[0]
    # Three lenses do best, so that the best one and the best two both have to be put in the list
    shares = {
        "3 a": 99.0,
        "3 b": 98.0,
        "3 c": 97.0,
        "3 d": 96.0,
        "2 a": 90.0,
        "2 b": 89.0,
        "1 a": 80.0,
    }
    designs = [replace(single, name=name, parts=[part] * int(name[0])) for name in shares]
    monkeypatch.setattr(collimator_adapter, "LISTED", 4)
    monkeypatch.setattr(
        collimator_adapter, "parallel_share", lambda design, _mm: shares.get(design.name, 0.0)
    )
    result = collimator_adapter._by_share(replace(found, designs=designs), 1.0)
    assert [design.name for design in result.designs] == ["3 a", "3 b", "2 a", "1 a"]


def test_a_wide_source_is_judged_by_how_little_the_lenses_add():
    values = collimator_values(**{SOURCE_MM: 1.0})
    assert is_wide(values) and not is_wide(collimator_values(**{SOURCE_MM: 0.01}))
    bench = OpticalModel(small_catalog(), empty=True)
    bench.add_lens("ACT508-200-B")
    own = judge(COLLIMATOR, values, bench.state, in_practice=False)
    assert 50.0 < own.design.value <= 100.0 and own.design.low is None
    assert own.bench.light_guide is not None
    # The blur of the lens is a small part of the source's width: 100 % is the most there is
    spread = {fact.name: fact.value for fact in own.design.facts}
    assert spread["Spread by the source"] == "0.29\u00b0"  # 1 mm over 200 mm
    assert spread["Spread by the source"] == f"{math.degrees(1.0 / 200.0):.2g}\u00b0"


# ----------------------------------------------------------------------- one's own


def test_ones_own_lenses_that_cannot_do_it_say_why():
    model = OpticalModel(load_catalog(), empty=True)
    model.add_lens("LC1611-B")  # it diverges
    imaging = checked_imaging(ASKED)
    with pytest.raises(ValueError, match="make no image"):
        imaging_judged(own_lenses(model.state), imaging)
    request = checked(collimator_adapter.request_of(collimator_values()))
    with pytest.raises(ValueError, match="cannot make the light of a source parallel"):
        collimator_judged(own_lenses(model.state), request)


def test_ones_own_lenses_are_judged_where_the_magnification_puts_the_object():
    model = two_lenses()
    values = {**imaging_form().starting_values(), "room_object_mm": 170.0, "longest": 200.0}
    own = imaging_judged(
        own_lenses(model.state), checked_imaging(imaging_adapter.request_of(values))
    )
    notes = " ".join(own.notes)
    assert "At the object there are" in notes and "mm long, more than" in notes
    shown = imaging_adapter.edge_magnification(
        own.state, checked_imaging(imaging_adapter.request_of(values))
    )
    assert shown == pytest.approx(2.0, abs=0.02)


# ------------------------------------------------------------------------ scripts


def test_a_script_finds_both_and_opens_them():
    bench = Bench(empty=True)
    bench._catalog = small_catalog()
    imaged = bench.find_imaging_lenses(
        0.0, 0.05, 1.0, [980.0], 1100.0, most_lenses=1, designs=1, as_built=False
    )
    assert bench.open_found_design(imaged.designs[0])
    assert bench._state().has_finite_object
    with pytest.raises(ValueError, match="NA of the source"):
        bench.find_collimator(0.0, 10.0, [980.0])
    with pytest.raises(ValueError, match="at least one wavelength"):
        bench.find_collimator(0.1, 10.0, [])


def test_the_forms_say_what_cannot_be():
    form = imaging_adapter.joined_form()
    start = form.starting_values()
    assert form.key == IMAGING and form.problem(start) == ("", "")
    for changes, row in (
        ({"magnification": 0.05}, "magnification"),
        ({"room_object_mm": 290.0}, "longest"),
        ({"free_space": True, "most_lenses": 1}, "free_space"),
    ):
        assert form.problem({**start, **changes})[0] == row


# ------------------------------------------------- what the review of the searches found


def test_lenses_of_another_focal_length_are_judged_at_the_na_of_the_source():
    values = collimator_values(**{NA: 0.13, "beam_mm": 10.0, "longest": 58.0})
    long, near = OpticalModel(load_catalog(), empty=True), OpticalModel(load_catalog(), empty=True)
    long.add_lens("AC254-200-B")  # its beam would be 52 mm wide, twice the lens
    own = judge(COLLIMATOR, values, long.state)
    assert "Only" in " ".join(own.design.notes) and "52" in " ".join(own.design.notes)
    near.add_lens("AC254-050-B")
    near.flip_lens(0)
    own = judge(COLLIMATOR, values, near.state)
    strehl = compute_psf(own.bench, with_picture=False).strehl
    light = compute_collimation(own.bench)
    assert light.output_diameter_mm == pytest.approx(2 * 0.13 * 50.0, rel=0.03)
    assert own.design.places[0][1] == pytest.approx(strehl, abs=0.03)


def test_the_advice_is_counted_from_the_source():
    gap = Adjustment("the first gap", GAP, 1, 1.0, 1.0, 0.1, 0.5, 0.7, 0.6, 0.2, 0.01)
    lens = replace(gap, what="the centring of lens 1 (A)", kind=CENTRING)
    advice = AdjustmentAdvice(
        "", "the distance to the image", 0.3, 0.01, 0.5, 0.4, [gap, lens], [], [2], 0.0, 60, 6, 0.0
    )
    turned = adjustments_turned(advice, 3)
    assert [each.number for each in turned.needed] == [2, 3] and turned.fixed_gaps == [1]
    assert "the second gap (between lens 2 and lens 3)" in turned.advice
    assert "centring of lens 3 (A)" in turned.advice and "The first gap can be" in turned.advice
    assert "moving the source" in turned.advice and "distance to the image" not in turned.advice


def test_a_gap_that_is_set_in_each_build_is_said_of_a_collimator_too():
    model = OpticalModel(small_catalog(), empty=True)
    model.add_lens("ACT508-400-B")
    model.add_lens("ACT508-400-B")
    values = collimator_values(most_lenses=2)
    reporter = collimator_adapter.reporter_of(values)
    design = collimator_judged(own_lenses(model.state), reporter.request)
    built = as_built(design.state, [980.0], 4)
    design.measures.as_built = replace(built, adjusted_gap=1)
    shown = reporter.design(design, "", "own", 0, True)
    assert "the first gap set for the most parallel light" in " ".join(shown.notes)


def test_a_large_image_is_focused_by_moving_the_object(imaged):
    design = imaged.designs[0]
    plain = AdjustmentAdvice(
        "", "the distance to the image", 230.0, 1.0, 0.9, 0.8, [], [], [], 0.0, 60, 6, 0.0
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(imaging_search, "advice_for_image", lambda *_others: plain)
        same = imaging_search.advice_for_object(design, ASKED, print, bool)
        large = imaging_search.advice_for_object(
            design, replace(ASKED, magnification=20.0), print, bool
        )
    assert same is plain
    assert large.focus_travel_mm == pytest.approx(230.0 / 400.0)
    assert "distance to the object, \u00b10.58 mm" in large.advice
    assert travel_words(230.4) == "230 mm" and travel_words(0.15) == "0.15 mm"


def test_the_best_single_lens_is_listed_whatever_the_others(imaged):
    single = replace(imaged.designs[0], name="one", parts=imaged.designs[0].parts[:1])
    pairs = [replace(single, name=f"two {n}", parts=[*single.parts] * 2) for n in range(3)]
    kept = imaging_search._first_with_each_count([*pairs, single], 2, fewest=1)
    assert [each.name for each in kept] == ["two 0", "one"]
    for row in imaged.by_lens_count[:2]:
        assert row.position, "the best with each number of lenses is in the list"


def test_an_imaging_result_is_valid_json_and_counts_each_pair_once(imaged):
    json.dumps(imaged.to_plain(), allow_nan=False)
    for each in imaged.coverage:
        assert 0 < each.allowed <= each.looked_at


def test_a_wide_sources_builds_say_how_parallel_a_real_one_leaves_the_light():
    """Its Strehl ratios would all be about 0: the builds are judged by the share of the spread (#630)."""
    values = collimator_values(**{SOURCE_MM: 0.05, "most_lenses": 2})
    assert is_wide(values)
    found = collimator_adapter.find_turned(
        values,
        {"designs": 2, "as_built_builds": 10},
        (300.0, 5.0),
        small_catalog(),
    )
    built = [design.spread_builds for design in found.designs]
    assert all(each is not None and len(each.each) == 10 for each in built)
    assert [each.median for each in built] == sorted((each.median for each in built), reverse=True)
    best = built[0]
    on_paper = collimator_adapter.parallel_share(found.designs[0], 0.05)
    # Without errors the builds measure what the design on paper does; with them it does worse
    assert best.designed == pytest.approx(on_paper, abs=0.02)
    assert best.low <= best.median < best.designed and best.low < best.designed - 0.02
    assert "nine builds in ten" in found.designs[0].notes[-1]
    assert found.designs[0].to_plain()["parallel_share_as_built"]["builds"] == 10


def test_a_wide_source_without_builds_says_its_share():
    values = collimator_values(**{SOURCE_MM: 1.0})
    found = collimator_adapter.find_turned(
        values, {"as_built": False}, (300.0, 5.0), small_catalog()
    )
    assert all(design.spread_builds is None for design in found.designs)
    assert not any("their Strehl ratios differ" in line for line in found.covered)
    assert "of the spread of its beam" in found.designs[0].notes[-1]


def test_a_source_that_is_too_wide_or_too_narrow_is_refused_at_its_own_row():
    form = collimator_adapter.joined_form()
    values = {**form.starting_values(), SOURCE_MM: 50.0, NA: 0.6}
    assert form.problem(values)[0] == "source" and "Too wide" in form.problem(values)[1]
    with pytest.raises(ValueError, match="0.001 to 50 mm wide"):
        collimator_adapter.find_turned(
            collimator_values(**{SOURCE_MM: 0.0005}), {}, (None, None), small_catalog()
        )


def test_an_ideal_lens_behind_is_left_out_and_said():
    own = replace(own_lenses(two_lenses().state), ideal_behind=True)
    imaging = checked_imaging(replace(ASKED, wavelengths_nm=VISIBLE_NM))
    request = checked(collimator_adapter.request_of(collimator_values()))
    for judged in (imaging_judged(own, imaging), collimator_judged(own, request)):
        assert IDEAL_BEHIND in judged.notes


# ------------------------------------------------------------- three imaging lenses


def test_three_lenses_grown_from_pairs_are_as_good_as_the_best_of_every_triple():
    """Every triple of a small table, at every pair of starting gaps, against the grown ones."""
    parts = (
        "AC254-050-A", "AC254-075-A", "AC254-100-A", "AC254-150-A", "LA1608-A", "LA1509-A",
        "LB1676-A", "LC1715-A", "LE1234-A", "LA1433-A",
    )  # fmt: skip
    request = checked_imaging(
        ImagingRequest(5.0, 0.1, 1.0, VISIBLE_NM, longest_mm=250.0, most_lenses=3)
    )
    catalog = load_catalog()
    table = LensShapeTable(LensCatalog([catalog.find(part) for part in parts]))
    lenses = _lenses_for(request, table).oriented
    task = imaging_search.imaging_task(request, lenses)

    def no_news(_fraction, _text):
        pass

    pair, _ = imaging_search.search_imaging(task, 2, no_news, bool)
    grown, coverage = imaging_search.search_imaging(task, 3, no_news, bool)
    assert coverage.finished and coverage.traced
    assert grown.combination.shape[1] == 3 and grown.merit[0] < pair.merit[0]

    count = len(lenses)
    every = np.stack(np.meshgrid(*[np.arange(count)] * 3, indexing="ij"), -1).reshape(-1, 3)
    grid_mm = np.asarray(imaging_task.GAP_SHARES) * request.longest_mm
    found = lens_search._Candidates()
    for gaps in itertools.product(grid_mm, grid_mm):
        allowed, gaps_mm = task.complete(every, np.tile(gaps, (len(every), 1)))
        sums = task.sums(every[allowed], gaps_mm[allowed])
        score = np.where(sums.rim_use < lens_search.RIM_USE_BY_SUMS, sums.merit, 99.0)
        found.add(every[allowed], gaps_mm[allowed], score)
    combination, gaps_mm, _score = found.best(6000, 3)
    _, merit = task.trace(combination, gaps_mm)
    best = np.argsort(merit)[:400]
    gaps_mm = imaging_task.refined(task, combination[best], gaps_mm[best], bool)
    _, merit = task.trace(combination[best], gaps_mm)
    assert grown.merit[0] <= 1.02 * merit.min()


def test_three_imaging_lenses_on_the_bench_and_with_a_space_kept_free():
    asked = replace(ASKED, most_lenses=3, fewest_lenses=3, designs=2)
    for space_mm in (None, 40.0):
        found = find_imaging_lenses(replace(asked, free_space_mm=space_mm), small_catalog())
        assert found.designs and all(each.lens_count == 3 for each in found.designs)
        for design in found.designs:
            whole_mm = design.pupil_distance_mm + design.measures.length_mm
            assert whole_mm <= ASKED.longest_mm + 1.0
            times = imaging_adapter.edge_magnification(design.state, checked_imaging(asked))
            assert times == pytest.approx(1.0, abs=0.02)
            if space_mm:
                assert max(design.space_and_pulse.free_between_mm) >= space_mm - 1e-3


def test_the_free_lengths_of_a_collimator_are_counted_from_the_source():
    found = collimator_adapter.find_turned(
        collimator_values(), {"as_built": False}, (300.0, 5.0), small_catalog()
    )
    design = found.designs[0]
    assert design.pupil_distance_mm == pytest.approx(design.measures.room_behind_mm)
    assert design.space_and_pulse.free_before_mm == pytest.approx(design.pupil_distance_mm, abs=6.0)
