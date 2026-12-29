"""The best mirror-symmetric relay to compare a 1:1 relay with (#608), on a small table of lenses: that
it is symmetric, what symmetry does to its aberrations, that no other of the table is better, and
that it changes nothing in the designs found."""

import json
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import relay_search, scan_relay_adapter
from raycrafter.core.lens_shapes import LensShapeTable
from raycrafter.core.relay_combinations import made_group, turned
from raycrafter.core.relay_lists import part_lists
from raycrafter.core.relay_request import RelayRequest, checked_relay
from raycrafter.core.relay_result import symmetry_sentence
from raycrafter.core.relay_search import find_scan_relays
from raycrafter.core.relay_symmetric import is_mirror_pair, mirror_pairs, mirrored
from raycrafter.core.relay_task import Relays, polish
from raycrafter.core.searched_design import AsBuilt
from raycrafter.core.seidel import TERM_NAMES, compute_seidel
from tests.small_relay_table import small_relay_catalog

FOCAL_MM = 80.0
ASKED = RelayRequest(
    back_aperture_mm=4.0,
    next_mirror="plain",
    scan_focal_mm=(FOCAL_MM, FOCAL_MM),
    most_lenses=4,
    wander_limit_percent=6.0,
    designs=2,
    as_built=False,
)


def never() -> bool:
    return False


@pytest.fixture(scope="module")
def task():
    request = checked_relay(ASKED)
    lenses = relay_search._lenses_for(request, LensShapeTable(small_relay_catalog()))
    return relay_search._task(request, lenses)


@pytest.fixture(scope="module")
def result():
    return find_scan_relays(ASKED, small_relay_catalog())


def test_a_lens_is_its_own_mirror_image_only_if_it_is_the_same_both_ways(task):
    partner = turned(task)
    assert (partner[partner] == np.arange(len(partner))).all()
    alone = np.flatnonzero(partner == np.arange(len(partner)))
    own = {int(task.lenses.shape_index[each]) for each in alone}
    same = {number for number, shape in enumerate(task.lenses.shapes) if shape.is_symmetric}
    assert own == same and same  # the table has some


@pytest.mark.parametrize("count", [2, 3])
def test_no_other_mirror_pair_of_the_table_is_better(task, count):
    """Against every one there is, begun with its first gap short and long, its mirror moved. The
    search has only the scan lenses that are the best by themselves, and exchanges their lenses."""
    pool = np.arange(len(task.lenses))
    ways = np.stack(np.meshgrid(*[pool] * count, indexing="ij"), axis=-1).reshape(-1, count)
    tried = []
    for first_mm in (1.0, 25.0, 50.0)[: 2 * count - 3]:
        gaps_mm = np.full((len(ways), count - 1), first_mm)
        settled = made_group(task, ways, gaps_mm, False, FOCAL_MM)
        relays = mirrored(task, settled.combination, settled.gaps_mm, settled.pupil_mm, FOCAL_MM)
        tried.append(polish(task, relays.best(400), 16, mirrored=True).merit.min())
    lists = part_lists(task, FOCAL_MM, False, {count}, (pool, pool, pool), lambda *_: None, never)
    (found,) = mirror_pairs(task, lists.groups, pool, FOCAL_MM, never)
    assert found.scan_count == count and is_mirror_pair(task, found).all()
    assert found.gaps_mm == pytest.approx(found.gaps_mm[:, ::-1], abs=1e-6)
    if count == 3:  # moved, not left as short as they can be
        assert np.ptp(found.gaps_mm[:, 0]) > 1.0
    assert found.merit[0] <= min(tried) + 1e-3


def test_other_gaps_or_another_lens_make_it_no_mirror_pair(task):
    lens = int(np.flatnonzero(turned(task) != np.arange(len(task.lenses)))[0])
    back = int(turned(task)[lens])

    def relays(combination, gaps_mm, scan_count=2):
        one = np.zeros(1)
        return Relays(np.array([combination]), scan_count, np.array([gaps_mm]), one, one, one)

    pair, gaps_mm = [lens, lens, back, back], [5.0, 90.0, 5.0]
    assert is_mirror_pair(task, relays(pair, gaps_mm)).all()
    assert not is_mirror_pair(task, relays(pair, [5.0, 90.0, 6.0])).any()
    assert not is_mirror_pair(task, relays([lens, lens, lens, back], gaps_mm)).any()
    assert not is_mirror_pair(task, relays(pair, gaps_mm, scan_count=3)).any()


def test_the_second_half_undoes_coma_distortion_and_lateral_colour(result):
    """Third-order sums of the whole against those of the halves: the odd ones cancel, spherical
    aberration is twice that of a half."""
    best = result.symmetric or result.designs[0]
    assert best.is_mirror_pair
    terms = compute_seidel(best.state).terms
    count = sum(len(lens.surfaces) for lens in best.state.elements[: best.scan_count])
    first, second = terms[:count].sum(axis=0), terms[count : 2 * count].sum(axis=0)
    place = {name: number for number, name in enumerate(TERM_NAMES)}
    for odd in ("S2", "S5", "CT"):
        assert abs((first + second)[place[odd]]) < 0.1 * abs(first[place[odd]]), odd
    spherical = place["S1"]
    assert (first + second)[spherical] == pytest.approx(2.0 * first[spherical], rel=0.05)


def test_it_is_a_mirror_pair_of_the_same_parts(result):
    design = result.symmetric or result.designs[0]
    parts, half = design.parts, design.scan_count
    assert half == 2 and len(parts) == 4
    for first, last in zip(parts[:half], reversed(parts[half:]), strict=True):
        assert (first.vendor, first.part_number) == (last.vendor, last.part_number)
    assert design.gaps_mm[0] == pytest.approx(design.gaps_mm[2], abs=0.01)
    surfaces = [
        surface for lens in design.state.elements[:-1] for surface in lens.surfaces_in_use()
    ]
    radii = np.array([surface.radius for surface in surfaces])
    assert radii == pytest.approx(-radii[::-1])


def test_the_designs_found_are_the_same_with_and_without_it(result, monkeypatch):
    monkeypatch.setattr(relay_search, "SAME_MAGNIFICATION", -1.0)
    without = find_scan_relays(ASKED, small_relay_catalog())
    assert without.symmetric is None and without.symmetry == ""
    ours, theirs = ([each.to_plain() for each in found.designs] for found in (result, without))
    assert json.dumps(ours) == json.dumps(theirs)


def test_a_symmetric_best_design_has_no_second_entry(result, monkeypatch):
    """The table's best design is no mirror pair, so it has the entry; were it one, it had not."""
    assert not result.designs[0].is_mirror_pair and result.symmetric is not None
    monkeypatch.setattr(
        relay_search, "is_mirror_pair", lambda _task, relays: np.ones(len(relays.merit), dtype=bool)
    )
    found = find_scan_relays(ASKED, small_relay_catalog())
    assert found.designs[0].is_mirror_pair and found.symmetric is None
    assert found.symmetry.startswith("The best design is symmetric itself")


def test_what_symmetry_costs_is_said(result):
    first = result.designs[0]
    parts = [replace(first.parts[0], part_number=name) for name in ("A", "B", "C", "A")]
    best = replace(first, is_mirror_pair=False, parts=parts)
    other = replace(best, parts=[best.parts[0]] * 4, kind="symmetric")

    def as_built(design, median):
        built = AsBuilt(median, 0.004, median - 0.1, median + 0.05, 0.5, 0.9, 30, [980.0], False)
        return replace(design, measures=replace(design.measures, as_built=built))

    said = symmetry_sentence(as_built(best, 0.82), as_built(other, 0.7), "")
    assert said == (
        "The best symmetric relay: 0.70 as built against 0.82, with only 1 kind of lens to buy "
        "instead of 3."
    )
    assert "too close" in symmetry_sentence(as_built(best, 0.82), as_built(other, 0.815), "")
    assert "symmetric itself" in symmetry_sentence(replace(best, is_mirror_pair=True), None, "")
    assert symmetry_sentence(best, None, "None was found") == "None was found."


def test_an_odd_number_of_lenses_has_none_and_says_why():
    found = find_scan_relays(
        replace(ASKED, fewest_lenses=3, most_lenses=3, designs=1), small_relay_catalog()
    )
    assert found.symmetric is None and "needs 4 or 6 lenses" in found.symmetry
    if found.designs:
        assert scan_relay_adapter._symmetry_words(found) == ""
        assert found.symmetry in scan_relay_adapter._searched(found)
