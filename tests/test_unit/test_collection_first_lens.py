"""The first lens behind an objective, in the light collection search (#616): it stands exactly where it
is asked to, may be wider than the cubes' cage takes, and the best of each size is compared.

The lenses and the photons are few, so that the tests take seconds."""

from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import (
    collection_adapter,
    collection_bounds,
    collection_phantom,
    collection_problem,
    collection_results,
)
from raycrafter.core.collection_into_guide import gaps_at_image
from raycrafter.core.collection_phantom import figure_rays, phantom_source
from raycrafter.core.collection_scene import (
    LensSlot,
    check_scene,
    focal_length_range_mm,
    into_guide,
    lens_diameter_range_mm,
    placings,
    recipe_a,
    scene_from_plain,
    scene_to_plain,
)
from raycrafter.core.collection_search import search_collection
from raycrafter.core.collection_sizes import (
    SIZE_NAMES,
    FirstLensSize,
    first_sizes,
    size_advice,
    size_of,
)
from raycrafter.core.collection_trace import scores
from raycrafter.lenscatalog.vendors import load_catalog
from tests.test_unit.test_collection_phantom import bench, few_photons, fewer_photons  # noqa: F401

FIRST_MM = 90.0
WIDE = LensSlot(focal_length_range_mm=(59.0, 61.0), diameter_range_mm=(24.0, 50.9))
NARROW = LensSlot(focal_length_range_mm=(15.0, 17.0), diameter_range_mm=(24.0, 25.6))


@pytest.fixture(scope="module")
def light(bench):  # noqa: F811
    with pytest.MonkeyPatch.context() as patch:
        fewer_photons(patch)
        yield phantom_source(bench._state(), 0.8, to_first_lens_mm=FIRST_MM)


def scene_with(light, lenses: int, **settings):
    """A few wide lenses first, and a few steep ones behind them."""
    scene = recipe_a(cubes=1, cube="C4W", lenses=lenses, suppliers=("Thorlabs",), source=light)
    slots = iter([WIDE] + [NARROW] * (lenses - 1))
    parts = tuple(next(slots) if isinstance(each, LensSlot) else each for each in scene.parts)
    return replace(scene, parts=parts, **settings)


@pytest.fixture(scope="module")
def pair(light):
    with pytest.MonkeyPatch.context() as patch:
        fewer_photons(patch)
        yield collection_results.finish(search_collection(scene_with(light, 2)))


# --- the distance ---


def test_the_first_lens_stands_exactly_where_it_is_asked_to(pair, light):
    assert pair.designs and pair.complete
    for design in pair.designs:
        assert design.gaps_mm[0] == FIRST_MM
        lens = design.state.elements[1]
        assert lens.z - collection_phantom.start_z_mm(design.state) == pytest.approx(FIRST_MM)
    best = pair.designs[0]
    allowed = 4.0 * np.hypot(best.score_error, best.checked_error)
    assert best.checked == pytest.approx(best.whole_glass_score, abs=allowed)


@pytest.mark.parametrize("lenses", [3, 4])
def test_more_lenses_keep_the_distance_too(light, lenses):
    outcome = search_collection(scene_with(light, lenses), time_limit_s=20.0)
    found = [*outcome.leaders, *(each for of in outcome.by_size.values() for each in of.values())]
    assert found
    assert {each.gaps[0] for each in found} == {FIRST_MM}


def test_no_design_beats_its_bound_at_the_exact_distance(light):
    prepared = collection_problem.prepare(scene_with(light, 2))
    first, last = prepared.slot_rows
    limits = []
    for rows, is_last in ((first, False), (last, True)):
        look = collection_bounds.first_look(prepared, rows, is_last)
        limits.append(
            collection_bounds.slot_bounds(prepared, rows, is_last, look, float(look.max()))
        )
    bound = collection_bounds.pair_bounds(prepared, *limits)
    chosen = np.array([[one, other] for one in first for other in last])
    _score, gaps, _ = collection_problem.evaluate(
        prepared, chosen, collection_problem.pair_starts(prepared, chosen, 4, 0)
    )
    assert (gaps[:, 0] == FIRST_MM).all()
    score = scores(prepared.lenses, prepared.path, figure_rays(light), chosen, gaps, 0)
    assert score.max() > 0.2
    assert (score <= bound.ravel() + 1e-9).all()


def test_a_distance_that_cannot_be_is_refused(bench, light):  # noqa: F811
    with pytest.raises(ValueError, match="distance to the first lens must be more than 0"):
        phantom_source(bench._state(), 0.8, to_first_lens_mm=0.0)
    with pytest.raises(ValueError, match="more than the 90 mm kept free"):
        phantom_source(bench._state(), 0.8, 90.0, 80.0)
    with pytest.raises(ValueError, match="No lens can stand 1 mm behind"):
        collection_problem.prepare(scene_with(replace(light, to_first_lens_mm=1.0), 2))
    scene = scene_with(light, 2)
    check_scene(scene)
    assert scene_from_plain(scene_to_plain(scene)) == scene


# --- the sizes ---


def test_only_lenses_in_front_of_the_first_cube_may_be_wider_than_the_cage(light):
    scene = recipe_a(cubes=2, cube="C4W", lenses=4, source=light)
    seen = set()
    for each in placings(scene):
        before = next(place for place, part in enumerate(each.parts) if part not in each.slots)
        for number in range(4):
            is_open = number < before
            seen.add((number, is_open))
            assert lens_diameter_range_mm(each, number) == (12.0, 50.9 if is_open else 25.6)
            assert focal_length_range_mm(each, number)[1] == (200.0 if is_open else 80.0)
    assert (1, True) in seen and (1, False) in seen
    guide = recipe_a(cubes=1, cube="C4W")
    assert lens_diameter_range_mm(guide, 0) == (12.0, 25.6)
    assert focal_length_range_mm(guide, 0) == (8.0, 80.0)


def test_the_lenses_of_a_slot_change_with_its_place(light):
    scene = recipe_a(cubes=1, cube="C4W", lenses=3, suppliers=("Thorlabs",), source=light)
    prepared = collection_problem.prepare(scene)
    for each in placings(scene):
        moved = collection_problem.placed(prepared, each)
        for number, rows in enumerate(moved.slot_rows):
            widest = max(moved.rows[row].diameter_mm for row in rows)
            assert widest == (50.8 if collection_problem.stands_in_the_open(each, number) else 25.4)


def test_the_light_into_the_first_lens_is_that_inside_its_clear_aperture(pair, light):
    """Counted by hand: the photons that are inside its clear aperture at that distance."""
    x, y, L, M, N = figure_rays(light).start  # noqa: N806
    height = np.hypot(x + FIRST_MM * L / N, y + FIRST_MM * M / N)
    prepared = pair.outcome.prepared[0]
    for design in pair.designs:
        row = next(
            number
            for number, each in enumerate(prepared.rows)
            if (each.part_number, each.turned) == (design.lenses[0], design.turned[0])
        )
        clear_mm = prepared.lenses.semi_diameter_mm[row, 0]
        # The front of a lens is curved, so the count at its vertex is only nearly the same
        assert design.into_first_lens == pytest.approx(np.mean(height <= clear_mm), abs=0.03)
        assert design.score < design.into_first_lens


def test_the_best_of_each_size_is_listed_and_a_wide_lens_brings_more(pair):
    rows = pair.by_first_lens_size
    tried = {SIZE_NAMES[size] for size in first_sizes(pair.outcome.prepared[0])}
    assert {row.size for row in rows} == tried and len(tried) >= 2
    for row in rows:
        design = pair.designs[row.position - 1]
        assert SIZE_NAMES[size_of(load_catalog()[design.lenses[0]].outer_diameter_mm)] == row.size
        assert design.score == row.delivered
    assert rows[-1].size == '2"' and rows[-1].delivered > rows[0].delivered + 0.03
    assert rows[-1].into_first_lens > rows[0].into_first_lens
    plain = collection_results.result_to_plain(pair)
    assert [each["size"] for each in plain["by_first_lens_size"]] == [row.size for row in rows]


def test_the_window_compares_the_sizes_and_says_what_is_left_out(pair):
    report = collection_adapter.report_of("asked", pair).report
    assert [each.size for each in report.first_sizes] == [
        row.size for row in pair.by_first_lens_size
    ]
    assert all(report.find(each.key) for each in report.first_sizes)
    assert pair.first_lens_advice in report.summary
    assert "dichroic" in " ".join(report.left_out)
    facts = {fact.name: fact.value for fact in report.designs[0].facts}
    assert facts["Objective to first lens"] == "90.0 mm" and "Into the first lens" in facts
    assert "\u00b1" in facts["As the bench shows it"]


@pytest.mark.parametrize(
    ("shares", "says"),
    [
        (
            (0.75, 0.82),
            'A first lens of 2" is worthwhile, as it captures 82 % of the light, against 75 % with '
            'one of up to 1".',
        ),
        (
            (0.81, 0.82),
            'A first lens of up to 1" is enough: it captures 81 % of the light, and no wider one more than '
            "82 %.",
        ),
        ((0.8, None), ""),
    ],
)
def test_the_advice_on_two_sizes(shares, says):
    rows = [FirstLensSize(size, delivered=share) for size, share in zip(('up to 1"', '2"'), shares)]
    assert size_advice(rows) == says


@pytest.mark.parametrize(
    ("shares", "worth", "also"),
    [
        # Each step is small, but the widest brings 4 points more than the last that was worth it
        (
            (0.79, 0.822, 0.835, 0.864),
            '2" is worthwhile, as it captures 86 % of the light, against 82 % with one of 30',
            "",
        ),
        (
            (0.75, 0.80, 0.81, 0.82),
            "30 mm is worthwhile, as it captures 80 %",
            "82 %, with one of 2",
        ),
    ],
)
def test_the_advice_steps_up_only_for_a_real_gain(shares, worth, also):
    rows = [FirstLensSize(size, delivered=share) for size, share in zip(SIZE_NAMES, shares)]
    said = size_advice(rows)
    assert worth in said and also in said
    assert "cannot be compared" in size_advice(rows, stopped=True)


def test_no_size_does_worse_when_more_lenses_are_allowed(light):
    """Designs with fewer lenses count for the best of each size: a third lens may bring nothing."""
    wide = LensSlot(focal_length_range_mm=(55.0, 80.0), diameter_range_mm=(24.0, 50.9))
    steep = LensSlot(focal_length_range_mm=(15.0, 18.0), diameter_range_mm=(24.0, 25.6))

    def best_of_each(lenses: int) -> dict[str, float]:
        scene = recipe_a(cubes=1, cube="C4W", lenses=lenses, suppliers=("Thorlabs",), source=light)
        slots = iter([wide] + [steep] * (lenses - 1))
        parts = tuple(next(slots) if isinstance(each, LensSlot) else each for each in scene.parts)
        outcome = search_collection(replace(scene, parts=parts), threads=2)
        found = collection_results.finish(outcome, check=False, threads=2)
        return {row.size: row.delivered or 0.0 for row in found.by_first_lens_size}

    two, three = best_of_each(2), best_of_each(3)
    assert len(two) >= 3 and two.keys() == three.keys()
    for size, share in two.items():
        assert three[size] > share - 0.01, size


def test_the_gaps_of_a_pair_start_from_the_image_of_the_objectives_back(light):
    scene = into_guide(light, 5.0, 0.59, images_back=True, suppliers=("Thorlabs",))
    scene = replace(scene, parts=(WIDE, NARROW))
    prepared = collection_problem.prepare(scene)
    first, last = prepared.slot_rows
    chosen = np.array([[one, other] for one in first for other in last])
    starts, least, _most = collection_problem.pair_starts(prepared, chosen, 0, 0)
    seen = 0
    for apart_mm in collection_problem.IMAGE_STARTS_MM:
        wanted, fits = gaps_at_image(prepared, chosen, least[:, 1] + apart_mm)
        for pair_starts, gaps in zip(starts[fits], wanted[fits]):
            assert np.isclose(pair_starts, gaps, atol=1e-6).all(axis=1).any()
            seen += 1
    assert seen


def test_a_first_lens_too_near_is_said_on_the_form_and_in_the_result(bench, light):  # noqa: F811
    for form in (
        collection_adapter.joined_phantom_form(bench._state),
        collection_adapter.joined_into_guide_form(bench._state),
    ):
        row, why = form.problem({**form.starting_values(), "to_first_lens_mm": 1.0})
        assert row == "to_first_lens_mm" and "2 mm" in why
    scene = scene_with(light, 2)
    said = "No lens can stand 1 mm behind the objective and keep 2 mm clear of it"
    report = collection_adapter._no_lens("asked", scene, said)
    assert report.why_nothing == f"{said}." and report.try_instead[0][0] == "to_first_lens_mm"
    # No row asks for the colour of a phantom's light
    assert all(
        row != "colours" for row, _advice in collection_adapter._no_lens("", scene).try_instead
    )


def test_the_window_counts_the_lenses_in_front_of_and_behind_the_first_cube(pair):
    said = collection_adapter.report_of("asked", pair).report.searched[0]
    counts = [len(rows) for rows in pair.outcome.prepared[0].slot_rows]
    assert counts[0] != counts[1]
    assert f"{counts[0]} lenses" in said and f"{counts[1]} behind it" in said
