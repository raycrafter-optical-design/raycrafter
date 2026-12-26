"""The light collection search (#593): the scene, the fast trace against ``collection``, the
bounds, the search and its statement, the results, and its use from scripts and over MCP.

The catalogue here is small (a narrow range of focal lengths and diameters) so that the tests
take seconds; the full catalogue is checked by scripts (``agent_docs/collection.md``)."""

import json
import time
from dataclasses import replace

import anyio
import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import collection_bounds, collection_problem, collection_results
from raycrafter.core.collection import compute_collection
from raycrafter.core.collection_scene import (
    ANY_CUBE,
    CageCube,
    CollectionScene,
    DetectorChoice,
    GlassCube,
    GuideSource,
    LensSlot,
    Makers,
    ceiling,
    check_scene,
    cube_choices,
    recipe_a,
    scene_from_plain,
    scene_to_plain,
)
from raycrafter.core.collection_search import search_collection
from raycrafter.core.collection_trace import scores
from raycrafter.core.instruments import instrument_id
from raycrafter.mcp_server.server import build_server

FEW = LensSlot(focal_length_range_mm=(15.0, 21.0), diameter_range_mm=(24.0, 25.6))
THORLABS = Makers(allowed=("Thorlabs",))


def small_scene(cubes: int = 1, lenses: int = 2, **settings) -> CollectionScene:
    """Recipe A with a handful of lenses for each slot."""
    scene = recipe_a(cubes=cubes, lenses=lenses, cube="C4W", **{"makers": THORLABS, **settings})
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


@pytest.fixture(autouse=True)
def fewer_rays(monkeypatch):
    """The leaders are tuned and scored with fewer rays than a real search uses, to save time."""
    monkeypatch.setattr(collection_results, "FIRST_TUNING_RAYS", 256)
    monkeypatch.setattr(collection_results, "TUNING_RAYS", 512)
    monkeypatch.setattr(collection_results, "SCORING_RAYS", 4096)
    monkeypatch.setattr(collection_results, "TUNED_FULLY", 10)
    monkeypatch.setattr(collection_results, "LEADER_STARTS", 4)
    monkeypatch.setattr(collection_results, "LEADER_REFINED", 1)


@pytest.fixture(scope="module")
def prepared():
    return collection_problem.prepare(small_scene())


@pytest.fixture(scope="module")
def found():
    with pytest.MonkeyPatch.context() as patch:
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
    assert ceiling(recipe_a(5.0, detector="PDA45")) == pytest.approx(0.945, abs=0.005)
    bare = replace(recipe_a(5.0), detector=DetectorChoice(shape="square", size_mm=3.0))
    # 3 x 3 mm at every angle over the guide's pi x 2.5^2 x 0.59^2: more than through a housing
    assert ceiling(bare) == 1.0
    small = replace(bare, detector=DetectorChoice(shape="round", size_mm=2.0))
    assert ceiling(small) == pytest.approx(1.0 / (2.5 * 0.59) ** 2, rel=0.01)


@pytest.mark.parametrize(
    ("scene", "reason"),
    [
        (replace(recipe_a(), parts=(LensSlot(),)), "two or three lens slots"),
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
    with pytest.raises(ValueError, match="has no diameter"):
        scene_from_plain({"source": {"diameter": 3}, "detector": {}, "parts": []})
    with pytest.raises(ValueError, match="kind is one of"):
        scene_from_plain({"source": {}, "detector": {}, "parts": [{"kind": "prism"}]})


def test_any_cube_means_every_cube_that_takes_the_light_that_way_all_of_one_cage():
    choices = cube_choices(recipe_a(cubes=2, cube=ANY_CUBE))
    names = {
        tuple(part.part for part in choice.parts if isinstance(part, CageCube))
        for choice in choices
    }
    assert ("C4W", "C4W") in names and ("DFM1/M", "C4W") in names
    assert ("DFM2", "C4W") not in names  # a 60 mm cage cube beside a 30 mm one


# --- the fast trace ---


def test_the_fast_score_agrees_with_collection(prepared):
    chosen = every_pair(prepared)[:6]
    _score, gaps, _trials = collection_problem.evaluate(
        prepared, chosen, collection_problem.pair_starts(prepared, chosen, 0, 0)
    )
    rays = collection_problem.guide_rays(prepared.scene.source, 1, 8192, 3)
    fast = scores(prepared.lenses, prepared.path, rays, chosen, gaps)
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


def violations(prepared, first: np.ndarray, last: np.ndarray) -> int:
    """How many of 60 random pairs score more than their bound, their gaps searched."""
    front, back = prepared.slot_rows
    random = np.random.default_rng(26)
    places = random.integers(0, len(front), 60), random.integers(0, len(back), 60)
    chosen = np.stack([front[places[0]], back[places[1]]], axis=1)
    score, _gaps, _trials = collection_problem.evaluate(
        prepared, chosen, collection_problem.pair_starts(prepared, chosen, 2, 1), refined=2
    )
    bound = collection_bounds.pair_bounds(prepared, first, last)[places]
    return int((score > bound).sum())


@pytest.mark.parametrize("cubes", [1, 2])
def test_no_pair_scores_more_than_its_bound(cubes):
    """Also with two cubes, where a bound taken at coarse distances only was broken (Job 26)."""
    more = replace(FEW, focal_length_range_mm=(14.0, 24.0), diameter_range_mm=(20.0, 25.6))
    scene = small_scene(cubes=cubes)
    parts = tuple(more if isinstance(part, LensSlot) else part for part in scene.parts)
    prepared = collection_problem.prepare(replace(scene, parts=parts))
    first = collection_bounds.first_slot_bounds(prepared, prepared.slot_rows[0])
    last = collection_bounds.last_slot_bounds(prepared, prepared.slot_rows[1])
    assert violations(prepared, first, last) == 0
    # The check has teeth: bounds that are too low by a tenth are caught
    assert violations(prepared, 0.9 * first - 0.01, 0.9 * last - 0.03) > 0


# --- the search ---


def test_the_search_finds_the_best_pair_and_says_what_it_proved(found, prepared):
    chosen = every_pair(prepared)
    score, _gaps, _trials = collection_problem.evaluate(
        prepared, chosen, collection_problem.pair_starts(prepared, chosen, 8, 0), refined=4
    )
    best = prepared.rows[chosen[score.argmax()][0]], prepared.rows[chosen[score.argmax()][1]]
    shown = {design.lenses for design in found.designs if design.tie_group == 1}
    assert tuple(row.part_number for row in best) in shown
    assert found.proven and found.margin_points >= 0.0
    assert (
        found.statement.startswith("Proven") and "gaps are searched, not proven" in found.statement
    )
    assert found.outcome.tried < found.outcome.combinations == len(chosen)
    assert max(design.score for design in found.designs) <= found.ceiling


def test_each_design_is_checked_by_collection_and_is_an_ordinary_design(found):
    for design in [*found.designs, found.first_try]:
        assert design.checked == pytest.approx(design.score, abs=0.01)
        assert design.score_range[0] <= design.score <= design.score_range[1]
        assert design.room_for_error <= design.score
    state = found.designs[0].state
    assert state.light_guide is not None and state.detector.part_number == "PMT5101/M"
    assert instrument_id(state, 1) is not None and len(state.elements) == 5
    assert state.image_z - state.source_z == pytest.approx(found.designs[0].length_mm)
    assert "ACL" in found.first_try_text
    json.dumps(collection_results.result_to_plain(found))  # plain data


def test_several_wavelengths_are_searched_together_and_agree_with_collection():
    scene = replace(KEPT, wavelengths_nm=(480.0, 650.0))
    result = collection_results.finish(search_collection(scene))
    design = result.designs[0]
    assert len(design.state.fields) == 6  # the guide's three points at both wavelengths
    assert design.checked == pytest.approx(design.score, abs=0.01)


def test_ties_are_one_group_ordered_by_room_for_error():
    def design(score, low, high, room):
        return collection_results.FoundDesign(
            ("a",), (False,), (), (), 0.0, score, (low, high), score, room
        )

    ordered = collection_results.in_tie_groups(
        [
            design(0.90, 0.88, 0.91, 0.5),
            design(0.89, 0.87, 0.90, 0.7),
            design(0.80, 0.79, 0.81, 0.9),
        ]
    )
    assert [each.tie_group for each in ordered] == [1, 1, 2]
    assert [each.room_for_error for each in ordered] == [0.7, 0.5, 0.9]


def test_a_stopped_search_gives_the_best_so_far_and_claims_nothing():
    calls = []

    def stop() -> bool:
        calls.append(1)
        return len(calls) > 9  # past the bounds, after the first batch of pairs

    more = small_scene(makers=Makers())  # every maker's lenses: too many pairs for one batch
    result = collection_results.finish(search_collection(more, stop=stop), check=False)
    assert result.outcome.stopped and not result.proven and np.isnan(result.margin_points)
    assert result.designs and result.statement.startswith("Not proven")
    at_once = collection_results.finish(
        search_collection(small_scene(), stop=lambda: True), check=False
    )
    assert at_once.designs == [] and "Nothing was found" in at_once.statement


def test_a_kept_lens_stays_and_a_preferred_maker_costs_the_others_its_margin():
    kept = LensSlot(part_number="ACL25416U-A", turned=True)
    scene = replace(small_scene(), parts=(kept, CageCube("C4W"), FEW))
    result = collection_results.finish(search_collection(scene), check=False)
    assert {design.lenses[0] for design in result.designs} == {"ACL25416U-A"}
    assert all(design.turned[0] for design in result.designs)

    makers = Makers(preferred="Thorlabs", margin_points=5.0)
    result = collection_results.finish(
        search_collection(replace(scene, makers=makers)), check=False
    )
    catalog = Bench(empty=True)._catalog
    for design in result.designs:
        others = sum(catalog[part].vendor != "Thorlabs" for part in design.lenses)
        assert design.ranking == pytest.approx(design.score - 0.05 * others)


def test_three_lenses_are_searched_and_never_called_proven():
    scene = small_scene(cubes=2, lenses=3)
    outcome = search_collection(scene, outer_lenses=(1, 2), time_limit_s=60.0)
    result = collection_results.finish(outcome, check=False)
    assert not result.proven and result.statement.startswith("Not proven")
    assert result.designs and len(result.designs[0].lenses) == 3
    assert result.designs[0].score > 0.5 and result.outcome.looked_up > 0
    # three lenses, a cube with a dichroic (two sections and the optic) and an empty one
    assert len(result.designs[0].state.elements) == 3 + 3 + 2


# --- scripts and MCP ---


def test_a_script_searches_and_opens_a_design():
    bench = Bench(empty=True)
    result = bench.search_light_collection(scene_to_plain(KEPT), processes=1)
    bench.open_collection_design(result.designs[0])
    assert [element.part_number for element in bench.elements if element.part_number][
        0
    ] == result.designs[0].lenses[0]
    assert bench.light_delivered().delivered == pytest.approx(result.designs[0].checked, abs=1e-6)


def call(server, name: str, arguments: dict) -> dict:
    result = anyio.run(server.call_tool, name, arguments)
    return json.loads(result.content[0].text)


def test_an_agent_starts_follows_and_opens_over_mcp():
    server = build_server()
    try:
        started = call(
            server,
            "start_collection_search",
            {"scene": scene_to_plain(KEPT), "processes": 1},
        )
        deadline = time.monotonic() + 180
        while (
            call(server, "collection_search_status", {"job_id": started["job_id"]})["state"]
            == "running"
        ):
            assert time.monotonic() < deadline
            time.sleep(0.3)
        result = call(server, "collection_search_result", {"job_id": started["job_id"]})
        assert result["proven"] and result["designs"][0]["number"] == 1
        opened = call(server, "open_collection_design", {"job_id": started["job_id"], "number": 1})
        assert opened["connected_to"] == "headless" and len(opened["elements"]) == 5
    finally:
        server.collection_search_jobs.close()
        server.gap_search_jobs.close()
        server.tolerance_jobs.close()
