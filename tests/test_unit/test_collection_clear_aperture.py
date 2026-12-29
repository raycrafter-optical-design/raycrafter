"""The light collection search ranks by the light inside the lenses' stated clear apertures, "in a
mount", and lists the share through the whole glass beside it (#593)."""

import copy
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import collection_bounds, collection_problem, collection_results
from raycrafter.core.clear_aperture import clear_diameter_in_mount, stated_clear_mm
from raycrafter.core.collection import compute_collection
from raycrafter.core.collection_scene import CageCube, LensSlot, recipe_a
from raycrafter.core.collection_search import search_collection
from raycrafter.core.collection_trace import scores
from raycrafter.lenscatalog.vendors import load_catalog

NOT_STATED = "11732"  # Edmund: its file passes light through the whole 40 mm, and states no more


def pair_scene(first: str, last: str, **settings):
    """A 3 mm guide, a kept lens, a cube, a kept lens and a PMT."""
    parts = (
        LensSlot(part_number=first, turned=True),
        CageCube("C4W"),
        LensSlot(part_number=last, turned=False),
    )
    return replace(recipe_a(cube="C4W", **settings), parts=parts)


@pytest.fixture(autouse=True)
def fewer_rays(monkeypatch):
    """The leaders are tuned and scored with fewer rays than a real search uses, to save time."""
    for name, count in {
        "FIRST_TUNING_RAYS": 256,
        "TUNING_RAYS": 512,
        "TUNED_FULLY": 6,
        "LEADER_STARTS": 2,
        "LEADER_REFINED": 1,
    }.items():
        monkeypatch.setattr(collection_results, name, count)
    monkeypatch.setattr(collection_problem, "SCORING_RAYS", 4096)


@pytest.mark.parametrize(
    ("part_number", "clear_mm", "is_stated"),
    [
        ("LA1509-A", 0.9 * 25.4, True),  # Thorlabs: 90 % of the diameter, beside the whole glass
        ("AL2520-A", 22.5, True),
        ("354340-AB", 2.0, True),  # the lens file already stops light inside the stated 5.1 mm
        ("49770", 24.4, True),  # Edmund: the file stops light at the stated aperture
        (NOT_STATED, 0.9 * 40.0, False),
        ("AC254-100-E3", 0.9 * 22.25, False),  # Thorlabs' page states none
    ],
)
def test_the_clear_aperture_of_a_catalogue_lens(part_number, clear_mm, is_stated):
    diameter_mm, stated = clear_diameter_in_mount(load_catalog()[part_number])
    assert (diameter_mm, stated) == (pytest.approx(clear_mm), is_stated)


def test_every_face_stops_light_at_the_clear_aperture_and_the_glass_is_kept_beside_it():
    prepared = collection_problem.prepare(pair_scene("ACL25416U-A", "AL2520-A"))
    first, last = (rows[0] for rows in prepared.slot_rows)
    for row, glass_mm, clear_mm in ((first, 25.4, 22.86), (last, 25.0, 22.5)):
        assert 2.0 * prepared.lenses.semi_diameter_mm[row, :2] == pytest.approx(clear_mm)
        assert 2.0 * prepared.whole_glass.semi_diameter_mm[row, :2] == pytest.approx(glass_mm)


def test_a_lens_with_no_stated_clear_aperture_gets_90_percent_and_a_note():
    result = collection_results.finish(
        search_collection(pair_scene("ACL25416U-A", NOT_STATED)), check=False
    )
    said = "11732: no clear aperture is stated; taken as 90 % of its diameter (36.0 mm)"
    assert said in result.designs[0].notes
    assert not any("ACL25416U-A: no clear" in note for note in result.designs[0].notes)


def test_both_shares_agree_with_collection_with_and_without_the_lenses_narrowed():
    """In a mount: the same design on the bench, its lenses cut down to the stated apertures."""
    prepared = collection_problem.prepare(pair_scene("ACL25416U-A", "AL2520-A"))
    chosen = np.array([[rows[0] for rows in prepared.slot_rows]])
    gaps = collection_problem.least_gaps(prepared, chosen) + [4.0, 15.0, 15.0, 4.0]
    rays = collection_problem.guide_rays(prepared.scene.source, 1, 8192, 3)
    in_mount, whole = (
        scores(lenses, prepared.path, rays, chosen, gaps)[0]
        for lenses in (prepared.lenses, prepared.whole_glass)
    )
    state = collection_results.design_state(prepared, chosen[0], gaps[0])
    assert whole == pytest.approx(compute_collection(state).delivered, abs=0.01)
    narrowed = copy.deepcopy(state)
    for lens in narrowed.lenses:
        lens.semi_aperture = 0.5 * stated_clear_mm(lens)[0]
    assert in_mount == pytest.approx(compute_collection(narrowed).delivered, abs=0.01)
    assert whole - in_mount > 0.03  # the design uses the glass near the edge


def test_the_search_ranks_and_bounds_by_the_share_in_a_mount():
    few = LensSlot(focal_length_range_mm=(15.0, 21.0), diameter_range_mm=(24.0, 25.6))
    scene = replace(
        recipe_a(5.0, cube="C4W", suppliers=("Thorlabs",)), parts=(few, CageCube("C4W"), few)
    )
    outcome = search_collection(scene)
    result = collection_results.finish(outcome, check=False)
    assert all(design.score <= design.whole_glass_score + 1e-9 for design in result.designs)
    assert all(design.ranking == design.score for design in result.designs)
    assert any(design.whole_glass_score - design.score > 0.01 for design in result.designs)
    best = max(design.score for design in result.designs)
    assert best - 0.01 <= next(each.score for each in result.designs if each.rank == 1)
    plain = collection_results.design_to_plain(result.designs[0])
    names = list(plain)
    assert names.index("delivered_in_mount") < names.index("delivered_through_whole_glass")

    # A lens's bound is lower with its clear aperture than with the whole glass
    prepared = outcome.prepared[0]
    glass = replace(prepared, lenses=prepared.whole_glass)
    for is_last, rows in enumerate(prepared.slot_rows):
        both = []
        for each in (prepared, glass):
            look = collection_bounds.first_look(each, rows, bool(is_last))
            both.append(collection_bounds.slot_bounds(each, rows, bool(is_last), look, look.max()))
        assert (both[0] <= both[1] + 0.02).all() and both[0].mean() < both[1].mean() - 0.005
