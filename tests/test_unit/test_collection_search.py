"""The light collection search (#593): the scene, the fast trace against ``collection``, the
bounds, the search and its statement, the results, and its use from scripts and over MCP.

The catalogue here is small (a narrow range of focal lengths and diameters) and most tests trace
fewer rays and tune fewer designs than a real search, so that they take seconds; the tests of the
bounds use the program's own numbers. The full catalogue is checked by scripts
(``agent_docs/collection.md``)."""

import json
import subprocess
import sys
import tempfile
import time
from dataclasses import replace

import anyio
import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import (
    collection_adapter,
    collection_bounds,
    collection_builds,
    collection_problem,
    collection_results,
    collection_search,
    collection_triples,
    lens_shapes,
)
from raycrafter.core.collection import compute_collection
from raycrafter.core.collection_build_errors import BuildErrors
from raycrafter.core.collection_builds import Builds
from raycrafter.core.collection_problem import pair_starts
from raycrafter.core.collection_scene import (
    ANY_CUBE,
    CageCube,
    CollectionScene,
    DetectorChoice,
    GlassCube,
    GuideSource,
    LensSlot,
    ceiling,
    check_scene,
    cube_choices,
    recipe_a,
    scene_from_plain,
    scene_to_plain,
)
from raycrafter.core.collection_search import search_collection
from raycrafter.core.collection_trace import light_past, most_light_past, scores
from raycrafter.core.instruments import instrument_id
from raycrafter.mcp_server.server import build_server

FEW = LensSlot(focal_length_range_mm=(15.0, 21.0), diameter_range_mm=(24.0, 25.6))
THORLABS = ("Thorlabs",)


def small_scene(cubes: int = 1, lenses: int = 2, **settings) -> CollectionScene:
    """Recipe A with a handful of lenses for each slot."""
    scene = recipe_a(cubes=cubes, lenses=lenses, cube="C4W", **{"suppliers": THORLABS, **settings})
    parts = tuple(FEW if isinstance(part, LensSlot) else part for part in scene.parts)
    return replace(scene, parts=parts)


# Both lenses kept: the search only finds their gaps
KEPT = replace(
    small_scene(),
    parts=(
        LensSlot(part_number="ACL25416U-A", turned=True),
        CageCube("C4W"),
        LensSlot(part_number="AL2520-A", turned=False),
    ),
)


def tune_less(patch) -> None:
    """The designs are tuned and scored with less work than a real search does."""
    for name, value in (
        ("FIRST_TUNING_RAYS", 256),
        ("TUNING_RAYS", 512),
        ("TUNED_FULLY", 10),
        ("LEADER_STARTS", 4),
        ("LEADER_REFINED", 1),
        ("FIRST_TRY_STARTS", 8),
        ("FIRST_TRY_REFINED", 2),
    ):
        patch.setattr(collection_results, name, value)
    patch.setattr(collection_problem, "SCORING_RAYS", 4096)
    patch.setattr(collection_builds, "BUILDS", 10)


def search_less(patch) -> None:
    """Rougher bounds and fewer designs handed on: for the tests that are not about them."""
    patch.setattr(collection_bounds, "FORWARD_RAYS", 256)
    patch.setattr(collection_bounds, "BACKWARD_RAYS", 1024)
    patch.setattr(collection_search, "LEADERS_KEPT", 12)
    patch.setattr(collection_search, "MORE_STARTS", 4)
    patch.setattr(collection_search, "MORE_REFINED", 2)
    patch.setattr(collection_results, "TUNED_FULLY", 4)


@pytest.fixture(autouse=True)
def fewer_rays(monkeypatch):
    tune_less(monkeypatch)


@pytest.fixture
def quick_search(monkeypatch):
    search_less(monkeypatch)


@pytest.fixture(scope="module")
def prepared():
    return collection_problem.prepare(small_scene())


@pytest.fixture(scope="module")
def found():
    with pytest.MonkeyPatch.context() as patch:
        tune_less(patch)
        search_less(patch)
        patch.setattr(collection_results, "TUNED_FULLY", 10)
        patch.setattr(collection_results, "TUNING_RAYS", 1024)
        patch.setattr(collection_results, "LEADER_STARTS", 8)
        patch.setattr(collection_results, "LEADER_REFINED", 2)
        return collection_results.finish(search_collection(small_scene()))


def every_pair(prepared) -> np.ndarray:
    front, back = prepared.slot_rows
    return np.array([[first, last] for first in front for last in back])


# --- the scene ---


def test_the_ceiling_is_size_times_na_through_the_housing():
    assert ceiling(recipe_a(3.0, detector="PMT5101/M")) == 1.0
    # Its window lets light in at steeper angles: 2.24 mm^2 of size x NA in place of 2.05
    assert ceiling(recipe_a(5.5, detector="PDA45")) == pytest.approx(0.852, abs=0.005)
    bare = replace(recipe_a(5.0), detector=DetectorChoice(shape="square", size_mm=3.0))
    # 3 x 3 mm at every angle over the guide's pi x 2.5^2 x 0.59^2: more than through a housing
    assert ceiling(bare) == 1.0
    small = replace(bare, detector=DetectorChoice(shape="round", size_mm=2.0))
    assert ceiling(small) == pytest.approx(1.0 / (2.5 * 0.59) ** 2, rel=0.01)


@pytest.mark.parametrize(
    ("scene", "reason"),
    [
        (replace(recipe_a(), parts=(LensSlot(),)), "two to five lens slots"),
        (
            replace(recipe_a(), parts=(CageCube("C4W"), LensSlot(), LensSlot())),
            "first and the last",
        ),
        (replace(recipe_a(), parts=(LensSlot(), GlassCube(), LensSlot())), "cube of glass"),
        (replace(recipe_a(), source=GuideSource(3.0, 0.59, "water")), "air only"),
        (replace(recipe_a(), detector=DetectorChoice(part_number="NOPE")), "NOPE"),
        (recipe_a(cube="C5W"), "no cage cube"),
        (
            replace(
                recipe_a(),
                parts=(LensSlot(), CageCube("C4W", "straight", "dichroic_passes"), LensSlot()),
            ),
            "tilted plate",
        ),
        (
            replace(
                recipe_a(), parts=(LensSlot(), CageCube("C4W", "straight", "mirror"), LensSlot())
            ),
            "does not take",
        ),
        (replace(recipe_a(), wavelengths_nm=()), "wavelength"),
        (replace(recipe_a(), wavelengths_nm=(555.0, 555.0)), "each wavelength once"),
        (replace(recipe_a(), wavelengths_nm=(float("nan"),)), "wavelength must be a number"),
        (replace(recipe_a(), clearance_mm="2"), "clearance must be a number"),
        (replace(recipe_a(), source=GuideSource(3.0, 1.2)), "NA is below 1"),
        (replace(recipe_a(), wavelengths_nm=555.0), "wavelengths must be a list"),
        (replace(recipe_a(), wavelengths_nm=None), "wavelengths must be a list"),
        (replace(recipe_a(), detector=DetectorChoice(part_number=5)), "must be a text, not 5"),
        (replace(recipe_a(), suppliers="Thorlabs"), "suppliers must be a list"),
        (replace(recipe_a(), suppliers=("thorlabs",)), "no supplier 'thorlabs'"),
        (replace(recipe_a(), preferred_supplier="Nobody"), "no supplier 'Nobody'"),
        (
            replace(recipe_a(), parts=(LensSlot(focal_length_range_mm=(80.0, 8.0)), LensSlot())),
            "from 80 to 8 mm",
        ),
    ],
)
def test_a_scene_that_cannot_be_served_is_refused_with_the_reason(scene, reason):
    with pytest.raises(ValueError, match=reason):
        check_scene(scene)


def test_a_lens_that_does_not_exist_or_a_slot_with_no_lens_is_refused():
    kept = replace(small_scene(), parts=(LensSlot(part_number="NOT-A-LENS"), CageCube("C4W"), FEW))
    with pytest.raises(ValueError, match="NOT-A-LENS"):
        collection_problem.prepare(kept)
    none = LensSlot(focal_length_range_mm=(9.131, 9.132))
    with pytest.raises(ValueError, match="No catalogue lens suits lens slot 1"):
        collection_problem.prepare(replace(small_scene(), parts=(none, CageCube("C4W"), FEW)))


def test_a_scene_survives_json_and_unknown_names_are_refused():
    scene = small_scene(cubes=2, lenses=3, longest_mm=250.0)
    assert scene_from_plain(json.loads(json.dumps(scene_to_plain(scene)))) == scene
    guide = {"diameter_mm": 3, "numerical_aperture": 0.59}
    with pytest.raises(ValueError, match="has no diameter"):
        scene_from_plain({"source": {**guide, "diameter": 3}, "detector": {}, "parts": []})
    with pytest.raises(ValueError, match="source needs numerical_aperture"):
        scene_from_plain({"source": {"diameter_mm": 3}, "detector": {}, "parts": []})
    with pytest.raises(ValueError, match="A scene needs named values"):
        scene_from_plain([])
    with pytest.raises(ValueError, match="parts must be a list"):
        scene_from_plain({"source": guide, "detector": {}, "parts": None})
    with pytest.raises(ValueError, match="detector needs named values"):
        scene_from_plain({"source": guide, "detector": "PDA45", "parts": []})
    with pytest.raises(ValueError, match="kind is one of"):
        scene_from_plain({"source": guide, "detector": {}, "parts": [{"kind": "prism"}]})


HOUSING = {
    "active_depth_mm": 5.0,
    "front_width_mm": 20.0,
    "openings": [{"from_mm": 0.0, "to_mm": 1.0, "diameter_mm": 9.0}],
}


@pytest.mark.parametrize(
    ("own", "why"),
    [
        ("mine", "needs named values"),
        ({"width": 3.0, "housing": HOUSING}, "has no width; it has shape, diameter_mm"),
        ({"shape": "square", "housing": HOUSING}, "is round or rectangle, not 'square'"),
        ({"shape": "rectangle", "width_mm": 3.0}, "needs width_mm and height_mm in mm"),
        ({"diameter_mm": "3", "housing": HOUSING}, "needs diameter_mm in mm, more than 0"),
        ({"diameter_mm": -3.0, "housing": HOUSING}, "needs diameter_mm in mm, more than 0"),
        ({"diameter_mm": 3.0, "housing": {}}, "housing needs active_depth_mm, front_width_mm"),
        ({"diameter_mm": 3.0, "housing": {**HOUSING, "openings": [5]}}, "openings, each with"),
        (
            {"diameter_mm": 3.0, "part_number": 7, "housing": HOUSING},
            "part_number of a detector of your own must be",
        ),
        ({"diameter_mm": 3.0}, "needs its housing"),
    ],
)
def test_ones_own_detector_written_badly_is_refused_in_words(own, why):
    """Each gave a KeyError, a TypeError or a search for a detector that cannot be."""
    plain = scene_to_plain(small_scene())
    with pytest.raises(ValueError, match=why):
        check_scene(scene_from_plain({**plain, "detector": {"own": own}}))


def test_ones_own_detector_is_read_back_from_json():
    own = {"shape": "rectangle", "width_mm": 3, "height_mm": 2.0, "housing": HOUSING}
    scene = scene_from_plain({**scene_to_plain(small_scene()), "detector": {"own": own}})
    check_scene(scene)
    assert scene.detector.part.height_mm == 2.0
    assert scene_from_plain(json.loads(json.dumps(scene_to_plain(scene)))) == scene


def test_any_cube_means_every_cube_that_takes_the_light_that_way_all_of_one_cage():
    choices = cube_choices(recipe_a(cubes=2, cube=ANY_CUBE))
    names = {
        tuple(part.part for part in choice.parts if isinstance(part, CageCube))
        for choice in choices
    }
    assert ("C4W", "C4W") in names and ("DFM1/M", "C4W") in names
    assert ("DFM2", "C4W") not in names  # a 60 mm cage cube beside a 30 mm one


@pytest.mark.usefixtures("quick_search")
@pytest.mark.parametrize("lenses", [2, 3])
def test_nothing_longer_than_asked_for_is_listed(lenses):
    """Once the ten were filled up with designs that were too long (Job 27)."""
    short = search_collection(small_scene(longest_mm=60.0, lenses=lenses, cubes=lenses - 1))
    assert short.tried and not short.leaders and not short.stopped
    said = collection_results.statement(short, [])
    assert said.startswith("Nothing was found: none of the") and said.endswith("within 60 mm.")


def test_a_kept_lens_says_what_its_coating_and_its_glass_do_not_cover():
    def with_kept(part_number: str) -> CollectionScene:
        return replace(KEPT, parts=(LensSlot(part_number=part_number), *KEPT.parts[1:]))

    infrared = collection_problem.prepare(with_kept("AL2520-C"))
    assert "not made for 555 nm" in infrared.rows[0].coating_note
    assert not collection_problem.prepare(KEPT).rows[0].coating_note
    with pytest.raises(ValueError, match="cannot be used at 555 nm"):  # silicon
        collection_problem.prepare(with_kept("LA8281-E"))


def test_the_same_lens_kept_in_one_slot_and_tried_in_the_other_costs_the_margin_once():
    edmund = LensSlot(part_number="33961")
    tried = LensSlot(focal_length_range_mm=(15.0, 21.0), diameter_range_mm=(24.0, 25.6))
    scene = replace(
        small_scene(suppliers=None, preferred_supplier="Thorlabs"),
        parts=(edmund, CageCube("C4W"), tried),
    )
    prepared = collection_problem.prepare(scene)
    front, back = prepared.slot_rows
    assert (prepared.penalty[front] == 0.0).all()
    others = [row for row in back if prepared.rows[row].vendor != "Thorlabs"]
    assert any(prepared.rows[row].part_number == "33961" for row in others)
    assert (prepared.penalty[others] == 0.05).all()


def test_lenses_no_longer_sold_are_left_out_and_counted():
    slot = LensSlot(focal_length_range_mm=(195.0, 205.0), diameter_range_mm=(50.0, 51.0))
    prepared = collection_problem.prepare(
        replace(small_scene(), parts=(slot, CageCube("C4W"), slot))
    )
    assert "AC508-200-A" not in {row.part_number for row in prepared.rows}
    assert prepared.left_out[0][lens_shapes.NO_LONGER_SOLD] == 3  # with those of coatings B and C


@pytest.mark.parametrize("wavelengths", [2, 3, 4])
def test_every_wavelength_gets_rays_from_the_whole_guide(wavelengths):
    """Taken simply in turn, the first of four got none from the core's outer half (Job 27)."""
    rays = collection_problem.guide_rays(GuideSource(3.0, 0.59), wavelengths, 1024, 7)
    area = np.hypot(rays.start[0], rays.start[1]) ** 2 / 1.5**2
    for colour in range(wavelengths):
        assert area[rays.colour == colour].mean() == pytest.approx(0.5, abs=0.06)


# --- the fast trace ---


def test_the_fast_score_agrees_with_collection(prepared):
    chosen = every_pair(prepared)[:6]
    _score, gaps, _trials = collection_problem.evaluate(
        prepared, chosen, collection_problem.pair_starts(prepared, chosen, 0, 0)
    )
    rays = collection_problem.guide_rays(prepared.scene.source, 1, 8192, 3)
    fast = scores(prepared.whole_glass, prepared.path, rays, chosen, gaps)
    for lenses, gap, share in zip(chosen[:3], gaps, fast):
        full = compute_collection(collection_results.design_state(prepared, lenses, gap))
        assert share == pytest.approx(full.delivered, abs=0.01)
        assert full.delivered > 0.3  # a design that delivers something


def test_a_gap_below_its_least_is_never_returned_and_a_longest_length_is_kept():
    short = collection_problem.prepare(small_scene(longest_mm=95.0))
    chosen = every_pair(short)
    score, gaps, _trials = collection_problem.evaluate(
        short, chosen, collection_problem.pair_starts(short, chosen, 2, 0)
    )
    assert (gaps >= collection_problem.least_gaps(short, chosen) - 1e-9).all()
    possible = ~collection_problem.is_too_long(short, chosen)
    assert possible.any()
    assert (short.length_of(chosen, gaps)[possible] <= 95.0 + 1e-6).all()


# --- the bounds ---


def bounds_of(prepared) -> tuple[np.ndarray, np.ndarray]:
    """The bounds of the first and of the last lenses."""
    both = []
    for is_last, rows in enumerate((prepared.slot_rows[0], prepared.slot_rows[-1])):
        look = collection_bounds.first_look(prepared, rows, bool(is_last))
        both.append(collection_bounds.slot_bounds(prepared, rows, bool(is_last), look, look.max()))
    return both[0], both[1]


@pytest.fixture(scope="module")
def two_cubes():
    """The small scene with two cubes and its lenses' bounds, which two tests read."""
    prepared = collection_problem.prepare(small_scene(cubes=2))
    return prepared, *bounds_of(prepared)


@pytest.mark.parametrize("cubes", [1, 2])
def test_no_pair_delivers_more_than_its_bound(cubes, request):
    """Random pairs, and the pairs that matter: those of the best bounds, their gaps searched hard.
    Two cubes too, where a bound taken at coarse distances only was broken (Job 26)."""
    if cubes == 2:
        prepared, first, last = request.getfixturevalue("two_cubes")
    else:
        prepared = request.getfixturevalue("prepared")
        first, last = bounds_of(prepared)
    chosen = every_pair(prepared)
    bound = collection_bounds.pair_bounds(prepared, first, last).ravel()
    random = np.random.default_rng(26).choice(len(chosen), 24, replace=False)
    places = np.concatenate([random, np.argsort(-bound)[:24]])
    score, gaps, _trials = collection_problem.evaluate(
        prepared, chosen[places], collection_problem.pair_starts(prepared, chosen[places], 4, 1), 3
    )
    delivered = collection_problem.true_scores(prepared, chosen[places], gaps)
    assert (delivered <= bound[places]).all()
    # The few rays that the gaps are fitted to say more than the design delivers (Job 27)
    assert (score - delivered).mean() > 0.002
    # The check has teeth: bounds that are too low by a tenth are caught
    low = collection_bounds.pair_bounds(prepared, 0.9 * first, 0.9 * last).ravel()
    assert (delivered > low[places]).any()


def test_the_most_light_past_a_lens_covers_the_distances_between_those_tried(prepared):
    """At the best of 2400 distances, with the cubes at any of 3, no lens passes more (Job 27)."""
    rows = prepared.slot_rows[0]
    least = prepared.front_mm[rows] + 2.0, prepared.back_mm[rows] + 2.0
    tolerance = np.full(len(rows), 0.001)
    bound = most_light_past(
        prepared.lenses, prepared.path, prepared.rays, 0, rows, least[0], 60.0, least[1], 60.0,
        tolerance,
    )  # fmt: skip
    for row, least_mm, to_cube_mm, most in zip(rows, *least, bound):
        distance, further = np.meshgrid(np.linspace(0.0, 60.0, 2400), [0.0, 5.0, 60.0])
        light = light_past(
            prepared.lenses, prepared.path, prepared.rays, 0, np.full(distance.size, row),
            least_mm + distance.ravel(), to_cube_mm + further.ravel(),
        )  # fmt: skip
        # 0.0003: what a ray loses changes a little between two places too
        assert light.max() - 0.0003 <= most <= light.max() + 0.02


def test_the_first_lenses_bounds_miss_no_distance_between_those_of_the_first_look(two_cubes):
    """With two cubes too, where a bound taken at coarse distances only was too low (Job 26)."""
    prepared, first, _last = two_cubes
    places = [4, 7]  # two that a coarse grid sells short by 1 and 3 points
    rows, bound = prepared.slot_rows[0][places], first[places]
    rays = collection_problem.guide_rays(
        prepared.scene.source, 1, collection_bounds.FORWARD_RAYS, collection_bounds.FORWARD_SEED
    )
    clearance_mm = prepared.scene.clearance_mm
    for row, most in zip(rows, bound):
        distance = prepared.front_mm[row] + clearance_mm + np.linspace(0.0, 60.0, 1200)
        light = light_past(
            prepared.lenses, prepared.path, rays, 0, np.full(distance.size, row), distance,
            np.full(distance.size, prepared.back_mm[row] + clearance_mm),
        )  # fmt: skip
        assert most >= light.max() - 0.0003


# --- the search ---


def test_the_search_finds_the_best_pair_and_claims_no_proof(found, prepared):
    chosen = every_pair(prepared)
    score, _gaps, _trials = collection_problem.evaluate(
        prepared, chosen, collection_problem.pair_starts(prepared, chosen, 8, 0), refined=2
    )
    best = prepared.rows[chosen[score.argmax()][0]], prepared.rows[chosen[score.argmax()][1]]
    shown = {design.lenses for design in found.designs if design.rank == 1}
    assert tuple(row.part_number for row in best) in shown
    assert found.complete and found.outcome.tried <= found.outcome.combinations == len(chosen)
    assert "prove" not in found.statement and "may do better at gaps" in found.statement
    assert max(design.score for design in found.designs) <= found.ceiling


def test_each_design_is_checked_by_collection_and_is_an_ordinary_design(found):
    for design in [*found.designs, found.first_try]:
        assert design.checked == pytest.approx(design.whole_glass_score, abs=0.01)
        assert design.score_range[0] <= design.score <= design.score_range[1]
        assert 0.0 < design.builds.at_least <= design.score + 0.01
    state = found.designs[0].state
    assert state.light_guide is not None and state.detector.part_number == "PMT5101/M"
    assert instrument_id(state, 1) is not None and len(state.elements) == 5
    assert state.image_z - state.source_z == pytest.approx(found.designs[0].length_mm)
    assert "ACL" in found.first_try_text
    outside = [note for each in found.designs for note in each.notes if "clear aperture" in note]
    assert outside and not set(outside) & set(found.notes)  # said of the design it concerns
    json.dumps(collection_results.result_to_plain(found))  # plain data


def test_a_first_try_that_the_search_finds_too_is_one_design_with_one_figure(found):
    """The same two lenses stood in the list twice, with two different figures."""
    lenses = [(design.lenses, design.turned) for design in found.designs]
    tried = found.first_try
    assert len(set(lenses)) == len(lenses)
    assert found.first_try_is_listed == ((tried.lenses, tried.turned) in lenses)
    listed, best = found.designs[-1], found.designs[0]
    for difference, better in (
        (0.01, 0),
        (-0.01, 1),
    ):  # the first try's arrangement, or the search's
        first = replace(listed, ranking=listed.ranking + difference, rank=0)
        designs, one = collection_results._first_try_once([best, listed], first)
        assert one is (first, listed)[better] and designs[0] is best and designs[1] is one
    turned = replace(listed, turned=tuple(not each for each in listed.turned))
    assert collection_results._first_try_once([best, listed], turned) == ([best, listed], turned)
    short = replace(listed, scene=replace(listed.scene, longest_mm=listed.length_mm - 5.0))
    assert collection_results._first_try_once([best, short], short)[0][1] is short

    once = replace(found, first_try=listed)
    report = collection_adapter.report_of("", once).report
    assert once.first_try_is_listed and not report.beside


@pytest.mark.usefixtures("quick_search")
def test_several_wavelengths_are_searched_together_and_agree_with_collection():
    scene = replace(KEPT, wavelengths_nm=(480.0, 650.0))
    result = collection_results.finish(search_collection(scene))
    design = result.designs[0]
    assert len(design.state.fields) == 6  # the guide's three points at both wavelengths
    assert design.checked == pytest.approx(design.whole_glass_score, abs=0.01)


def test_only_designs_within_a_point_of_the_best_of_them_are_a_tie():
    """Overlapping coating ranges once made 61 % and 65 % equal (Job 27)."""

    def design(score, room):
        coating_range = (score - 0.04, score + 0.02)  # they all overlap
        return collection_results.FoundDesign(
            ("a",), (False,), (), (), (), 0.0, score, coating_range, score,
            builds=Builds(BuildErrors(), score, (room,), (room,)),
        )  # fmt: skip

    # no chain: 0.886 is within a point of 0.895, but not of the best of that tie
    ordered = collection_results.in_order(
        [design(0.886, 0.9), design(0.90, 0.5), design(0.895, 0.7), design(0.86, 0.95)]
    )
    assert [each.rank for each in ordered] == [1, 1, 3, 4]
    assert [each.forgives for each in ordered] == [0.7, 0.5, 0.9, 0.95]


@pytest.mark.usefixtures("quick_search")
def test_a_stopped_search_gives_the_best_so_far_and_claims_nothing(monkeypatch):
    monkeypatch.setattr(collection_search, "BATCH", 8)  # of the 64 pairs
    calls = []

    def stop() -> bool:
        calls.append(1)
        return len(calls) > 17  # past the bounds, after the first batch of pairs

    result = collection_results.finish(search_collection(small_scene(), stop=stop), check=False)
    assert result.outcome.stopped and not result.complete
    assert result.designs and "search was stopped" in result.statement
    assert result.untried_at_most > result.designs[0].score  # so a better pair may exist
    at_once = collection_results.finish(
        search_collection(small_scene(), stop=lambda: True), check=False
    )
    assert at_once.designs == [] and "Nothing was found" in at_once.statement


def look_soon(patch, least_look: float = 0.8) -> None:
    """Pairs are only looked at after the first 16 of the 64, and passed over sooner."""
    patch.setattr(collection_search, "BATCH", 16)
    patch.setattr(collection_search, "SEARCHED_ALL", 16)
    patch.setattr(collection_search, "LEAST_LOOK", least_look)


@pytest.mark.usefixtures("quick_search")
def test_with_very_many_pairs_those_far_behind_are_only_looked_at(monkeypatch):
    full = search_collection(small_scene(cubes=0))
    assert not full.looked_up  # so few are all searched
    look_soon(monkeypatch)
    quick = search_collection(small_scene(cubes=0))
    assert quick.looked_up and quick.tried + quick.looked_up == full.tried
    ten = [each.chosen for each in full.leaders[:10]]
    assert [each.chosen for each in quick.leaders[:10]] == ten

    # The result says that they were passed over by no bound, in each of its forms
    result = collection_results.finish(quick, check=False)
    count = f"{quick.looked_up:,}"
    assert result.complete and f"{count} more were looked at" in result.statement
    assert "no bound, so one of them may still belong here" in result.statement
    plain = collection_results.result_to_plain(result)
    assert plain["looked_up"] == quick.looked_up and "no bound" in plain["complete_explained"]
    in_window = " ".join(collection_adapter._searched(result))
    assert f"{count} only at a few" in in_window and "may still belong here" in in_window
    assert "looked at" not in collection_results.finish(full, check=False).statement


def test_the_look_keeps_well_clear_of_the_pairs_that_belong_to_the_ten_best():
    """Of a 5 mm guide onto a PDA45 the tenth best is the pair that the look sells shortest: 0.47 of
    what it brings. A share of a third would leave it a margin of 1.4 only."""
    kept = (
        LensSlot(part_number="LB5774", turned=False),
        LensSlot(part_number="ACL25416U-A", turned=False),
    )
    scene = replace(
        recipe_a(
            5.0, detector="PDA45", cubes=0, wavelengths_nm=(450.0, 500.0, 550.0, 600.0, 650.0)
        ),
        parts=kept,
    )
    pair = collection_problem.prepare(scene)
    chosen = np.array([[pair.slot_rows[0][0], pair.slot_rows[1][0]]])
    starts = pair_starts(pair, chosen, 0, 0)
    look = collection_problem.first_look(pair, chosen, starts[0])
    _score, gaps, _trials = collection_problem.evaluate(pair, chosen, starts)
    brings = collection_problem.true_scores(pair, chosen, gaps)
    assert brings[0] == pytest.approx(0.54, abs=0.02)
    assert look[0] >= 2.0 * collection_search.LEAST_LOOK * brings[0]


def test_exactly_the_pairs_whose_look_gives_too_little_are_passed_over():
    pairs = collection_problem.prepare(small_scene(cubes=0))
    chosen = every_pair(pairs)
    look = collection_problem.first_look(pairs, chosen, pair_starts(pairs, chosen, 0, 0)[0])
    least = float(np.median(look))
    searched = collection_search._pairs_task(pairs, chosen, 1.0, 0)[0]
    score, _gaps, _trials, passed = collection_search._pairs_task(pairs, chosen, 1.0, 0, least)
    assert passed == (look < least).sum() > 0
    np.testing.assert_array_equal(score, np.where(look < least, 0.0, searched))


def test_the_look_counts_the_light_inside_the_clear_apertures_as_the_ranking_does():
    pairs = collection_problem.prepare(small_scene(cubes=0))
    chosen = every_pair(pairs)
    gaps = pair_starts(pairs, chosen, 0, 0)[0]
    look = collection_problem.first_look(pairs, chosen, gaps)
    to_the_edge = replace(pairs, lenses=pairs.whole_glass)
    assert (collection_problem.first_look(to_the_edge, chosen, gaps) - look).max() > 0.1


@pytest.mark.usefixtures("quick_search")
def test_with_a_cube_between_the_lenses_no_pair_is_only_looked_at(monkeypatch):
    """The bounds do well there. "Whichever is best" once came to it, as it counted the pairs of
    all the cubes together."""
    look_soon(monkeypatch, 1.0)
    for way in ("reflected", "straight"):
        scene = small_scene()
        cube = CageCube("C4W", way)
        with_cube = search_collection(replace(scene, parts=(FEW, cube, FEW)))
        assert with_cube.tried > 16 and not with_cube.looked_up


@pytest.mark.usefixtures("quick_search")
@pytest.mark.parametrize("cubes", [0, 1])
def test_the_number_of_threads_changes_nothing(monkeypatch, cubes):
    """What is dropped or passed over depended on it, and so did the random gaps to start from."""
    look_soon(monkeypatch)
    monkeypatch.setattr(collection_search, "ALL_THROUGH", 2.0)
    monkeypatch.setattr(collection_search, "WORTH_MORE_STARTS", 0.3)  # more pairs start at random
    one, three = (search_collection(small_scene(cubes=cubes), threads=n) for n in (1, 3))
    assert one.leaders == three.leaders
    assert (one.tried, one.looked_up, one.trials) == (three.tried, three.looked_up, three.trials)
    first, second = (collection_results.finish(each, check=False).designs for each in (one, three))
    assert [(each.lenses, each.gaps_mm, each.score) for each in first] == [
        (each.lenses, each.gaps_mm, each.score) for each in second
    ]


@pytest.mark.usefixtures("quick_search")
def test_the_search_ends_once_no_pair_can_bring_more_than_the_ten(monkeypatch):
    """Behind a small guide every pair brings about all of the light: all were searched, for 6
    minutes with Thorlabs' lenses alone, though ten as good as any had been found at once."""
    monkeypatch.setattr(collection_search, "BATCH", 16)
    small = replace(small_scene(cubes=0), source=GuideSource(1.0, 0.1))
    result = collection_results.finish(search_collection(small), check=False)
    assert result.complete and result.outcome.tried < result.outcome.combinations
    best = max(design.ranking for design in result.designs)
    assert result.untried_at_most <= best + collection_search.HARDLY_BETTER <= best + 0.002
    assert "less than the best" in result.statement or "no more than the best" in result.statement


def test_the_pairs_of_the_very_highest_bounds_are_tried_first(prepared, monkeypatch):
    """Behind a small guide they bring just that; those with the best coatings once came late."""
    monkeypatch.setattr(collection_search, "BATCH", 8)
    front, back = prepared.slot_rows
    bound = np.random.default_rng(5).uniform(0.86, 0.94, (len(front), len(back)))  # all about 0.9
    order = collection_search.trial_order(prepared, bound)
    assert set(order[:8]) == set(np.argsort(-bound.ravel())[:8])
    assert sorted(order) == list(range(bound.size))  # each once


def test_a_pair_that_loses_light_only_in_its_glass_is_not_tried_again(prepared):
    """Thousands of pairs behind a small guide bring all that their coatings let through: trying
    them again from more gaps took most of that search's time, and won nothing."""
    small = collection_problem.prepare(replace(small_scene(cubes=0), source=GuideSource(1.0, 0.1)))
    for each, is_tried_again in ((small, False), (prepared, True)):  # the other: a 3 mm guide
        chosen = every_pair(each)
        once = collection_problem.evaluate(each, chosen, pair_starts(each, chosen, 0, 0))[2].sum()
        traced = collection_search._pairs_task(each, chosen, 0.01, 0)[2]
        assert traced > 1.5 * once if is_tried_again else traced == once


@pytest.mark.usefixtures("quick_search")
def test_a_kept_lens_stays_and_a_preferred_supplier_costs_the_others_its_margin():
    kept = LensSlot(part_number="ACL25416U-A", turned=True)
    scene = replace(small_scene(), parts=(kept, CageCube("C4W"), FEW))
    result = collection_results.finish(search_collection(scene), check=False)
    assert {design.lenses[0] for design in result.designs} == {"ACL25416U-A"}
    assert all(design.turned[0] for design in result.designs)

    preferring = replace(
        scene, suppliers=None, preferred_supplier="Thorlabs", preference_margin_points=5.0
    )
    result = collection_results.finish(search_collection(preferring), check=False)
    catalog = Bench(empty=True)._catalog
    for design in result.designs:
        others = sum(catalog[part].vendor != "Thorlabs" for part in design.lenses)
        assert design.ranking == pytest.approx(design.score - 0.05 * others)


@pytest.mark.usefixtures("quick_search")
def test_three_lenses_are_searched_and_never_called_complete():
    scene = small_scene(cubes=2, lenses=3)
    outcome = search_collection(scene, outer_lenses=(1, 2), time_limit_s=60.0)
    result = collection_results.finish(outcome, check=False)
    assert not result.complete and result.statement.startswith("A better design may exist")
    assert result.designs and len(result.designs[0].lenses) == 3
    assert result.designs[0].score > 0.5 and result.outcome.looked_up > 0
    # three lenses, a cube with a dichroic (two sections and the optic) and an empty one
    assert len(result.designs[0].state.elements) == 3 + 3 + 2


def test_three_lenses_are_sifted_at_every_wavelength():
    """A last lens's table differs from colour to colour; once only the first was looked at."""
    scene = replace(small_scene(cubes=2, lenses=3), wavelengths_nm=(450.0, 650.0))
    prepared = collection_problem.prepare(scene)
    first, last = prepared.slot_rows[0][:1], prepared.slot_rows[2][:1]
    light = collection_bounds.first_slot_light(prepared, first)
    plan = collection_triples._Plan(prepared, first, last, light)
    collection_triples._tables_task(prepared, plan, np.array([0]))
    blue, red = plan.tables[0]
    assert np.nanmax(np.abs(blue - red)) > 0.01
    # and each ray is looked up in the table of its own colour
    most = collection_triples._sift_task(prepared, plan, 0)[0].max()
    plan.tables[:, 1] = np.nan
    assert collection_triples._sift_task(prepared, plan, 0)[0].max() < 0.8 * most


# --- scripts and MCP ---


@pytest.mark.usefixtures("quick_search")
def test_a_script_searches_and_opens_a_design():
    bench = Bench(empty=True)
    result = bench.find_collection_lenses(scene_to_plain(KEPT), threads=1)
    bench.open_found_design(result.designs[0])
    assert [element.part_number for element in bench.elements if element.part_number][
        0
    ] == result.designs[0].lenses[0]
    assert bench.light_delivered().delivered == pytest.approx(result.designs[0].checked, abs=1e-6)


def test_a_script_with_no_main_guard_can_search_with_several_threads(tmp_path):
    """Worker processes ran the user's script again, and the search broke (Job 27)."""
    script = tmp_path / "search.py"
    script.write_text(
        "import json, sys\n"
        "from raycrafter import Bench\n"
        "from raycrafter.core import collection_bounds as bounds, collection_results as results\n"
        "from raycrafter.core import collection_problem as problem\n"
        "bounds.FORWARD_RAYS, bounds.BACKWARD_RAYS = 256, 1024\n"
        "results.FIRST_TRY_STARTS, results.FIRST_TRY_REFINED = 4, 1\n"
        "results.FIRST_TUNING_RAYS = results.TUNING_RAYS = problem.SCORING_RAYS = 256\n"
        "scene = json.loads(sys.argv[1])\n"
        "result = Bench(empty=True).find_collection_lenses(scene, threads=2, time_limit_s=0)\n"
        "print(result.statement)\n"
    )
    ran = subprocess.run(
        [sys.executable, str(script), json.dumps(scene_to_plain(KEPT))],
        capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    assert "Nothing was found" in ran.stdout, ran.stderr


def test_opening_a_design_keeps_unsaved_work_unless_told_otherwise(found):
    bench = Bench(empty=True)
    bench.add_lens("LA1509-A")
    with pytest.raises(ValueError, match="unsaved"):
        bench.open_found_design(found.designs[0])
    bench.open_found_design(found.designs[0], discard_unsaved=True)
    assert len(bench.elements) == 5


def call(server, name: str, arguments: dict) -> dict:
    result = anyio.run(server.call_tool, name, arguments)
    return json.loads(result.content[0].text)


def test_an_agent_starts_follows_and_opens_over_mcp(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    server = build_server()
    jobs = server.collection_search_jobs
    try:
        assert not list(tmp_path.glob("raycrafter_collection_*"))  # made for the first search only
        asked = {"scene": scene_to_plain(KEPT), "threads": 1}
        job = {"job_id": call(server, "start_collection_search", asked)["job_id"]}
        # A second, long search, started now so that both processes start at the same time
        under_way = jobs.start(scene_to_plain(recipe_a()), 1)
        deadline = time.monotonic() + 180
        while call(server, "collection_search_status", job)["state"] == "running":
            assert time.monotonic() < deadline
            time.sleep(0.3)
        result = call(server, "collection_search_result", job)
        assert result["complete"] and result["designs"][0]["rank"] == 1
        assert "removed when this server ends" in result["save_note"]
        saved = result["designs"][0]["project_file"]
        opened = call(server, "load_project", {"file_path": saved})
        assert opened["connected_to"] == "headless" and len(opened["elements"]) == 5
        assert call(server, "finish_collection_search", job)["state"] == "done"  # too late: no harm

        # A search under way when the server ends leaves no process and no files
        while jobs.status(under_way)["doing"] == "Starting":
            time.sleep(0.1)
        process = jobs._jobs[under_way].worker._process
        assert process.poll() is None
        jobs.close()
        assert process.poll() is not None and not list(tmp_path.glob("raycrafter_collection_*"))
    finally:
        jobs.close()


@pytest.mark.usefixtures("quick_search")
def test_it_can_be_ended_in_its_last_step():
    outcome = search_collection(small_scene())
    asked = []
    result = collection_results.finish(outcome, stop=lambda: bool(asked) or asked.append(True))
    assert all(design.builds is None for design in result.designs)
    assert all(collection_results.NOT_CHECKED in design.notes for design in result.designs)
    assert any(note.startswith("It was ended early") for note in result.notes)


@pytest.mark.usefixtures("quick_search")
def test_a_search_stopped_earlier_still_checks_its_designs():
    result = collection_results.finish(search_collection(small_scene()), stop=lambda: True)
    assert not any(collection_results.NOT_CHECKED in design.notes for design in result.designs)
