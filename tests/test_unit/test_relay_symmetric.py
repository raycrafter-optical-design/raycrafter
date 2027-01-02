"""The best mirror-symmetric relay in the list of a 1:1 relay (#608), on a small table of lenses: that
it is symmetric, what symmetry does to its aberrations, that no other of the table is better, that it is
judged and ranked as the designs found are, and that it changes nothing in those."""

import json
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import relay_search, scan_relay_adapter
from raycrafter.core.lens_shapes import LensShapeTable
from raycrafter.core.relay_combinations import made_group, turned
from raycrafter.core.relay_lists import RelayCoverage, SearchedRelays, part_lists
from raycrafter.core.relay_request import RelayRequest, checked_relay
from raycrafter.core.relay_result import symmetry_sentence
from raycrafter.core.relay_search import find_scan_relays
from raycrafter.core.relay_symmetric import is_mirror_pair, mirror_pairs, mirrored
from raycrafter.core.relay_task import Relays, polish
from raycrafter.core.scan_relay_form import LIST_ONLY_KEYS
from raycrafter.core.search_report import report_from_plain, report_to_plain
from raycrafter.core.searched_design import AsBuilt, Stopped
from raycrafter.core.seidel import TERM_NAMES, compute_seidel
from raycrafter.core.tube_lens_result import FOUND
from tests.small_relay_table import small_relay_catalog

FOCAL_MM = 80.0
ASKED = RelayRequest(
    flat_field=True,  # a focus for each angle: test_search_own_focus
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
def lists():
    """What the search's lists give, made once: that takes most of its time."""
    made = []
    search = relay_search.searched_relays

    def searched(*asked):
        made.append(search(*asked))
        return made[-1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(relay_search, "searched_relays", searched)
        found = find_scan_relays(ASKED, small_relay_catalog())
    return found, made[0]


@pytest.fixture(scope="module")
def result(lists):
    return lists[0]


@pytest.fixture
def made_lists(lists, monkeypatch):
    """The lists are not made again, and nothing to buy is set up."""
    monkeypatch.setattr(relay_search, "searched_relays", lambda *_: lists[1])
    for to_buy in ("_pairs_to_buy", "scan_lenses_twice"):
        monkeypatch.setattr(relay_search, to_buy, lambda *_: ([], []))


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
    best = result.symmetric
    terms = compute_seidel(best.state).terms
    count = sum(len(lens.surfaces) for lens in best.state.elements[: best.scan_count])
    first, second = terms[:count].sum(axis=0), terms[count : 2 * count].sum(axis=0)
    place = {name: number for number, name in enumerate(TERM_NAMES)}
    for odd in ("S2", "S5", "CT"):
        assert abs((first + second)[place[odd]]) < 0.1 * abs(first[place[odd]]), odd
    spherical = place["S1"]
    assert (first + second)[spherical] == pytest.approx(2.0 * first[spherical], rel=0.05)


def test_it_is_a_mirror_pair_of_the_same_parts(result):
    design = result.symmetric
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


def as_built(median: float, builds: int = 30) -> AsBuilt:
    return AsBuilt(median, 0.004, median - 0.1, median + 0.05, 0.5, 0.9, builds, [980.0], False)


def with_built(design, median: float | None):
    built = None if median is None else as_built(median)
    return replace(design, measures=replace(design.measures, as_built=built))


def judged_search(monkeypatch, medians, stop_at_symmetric: bool = False):
    """A search whose designs come out as built as ``medians`` says: (symmetric, others, those to compare
    with). Also who was judged, in order: (design, builds asked for, the best before it)."""
    asked = []

    def judge(design, request, progress, stop, best=None):
        asked.append((design, request.as_built_builds, best))
        if design.is_mirror_pair and design.kind == FOUND and stop_at_symmetric:
            raise Stopped
        which = 2 if design.kind != FOUND else 0 if design.is_mirror_pair else 1
        design.measures.as_built = as_built(medians[which], request.as_built_builds)

    monkeypatch.setattr(relay_search, "_add_as_built", judge)
    request = replace(ASKED, as_built=True, as_built_builds=30, adjustments=False)
    return find_scan_relays(request, small_relay_catalog()), asked


def report_of(found):
    """What the window shows of it."""
    values = scan_relay_adapter.joined_form(True).starting_values()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(scan_relay_adapter, "find_scan_relays", lambda *_: found)
        return scan_relay_adapter.run(values, lambda _: None, never)


def test_the_designs_found_are_the_same_with_and_without_it(result, monkeypatch):
    monkeypatch.setattr(relay_search, "SAME_MAGNIFICATION", -1.0)
    without = find_scan_relays(ASKED, small_relay_catalog())
    assert without.symmetric is None and without.symmetry == ""
    assert len(without.designs) == ASKED.designs == len(result.designs) - 1  # one row more
    found = [each for each in result.designs if not each.is_mirror_pair]
    ours, theirs = (
        [{**each.to_plain(), "rank": 0} for each in designs] for designs in (found, without.designs)
    )
    assert json.dumps(ours) == json.dumps(theirs)


def test_the_best_is_ranked_first_and_the_advice_names_it(made_lists, monkeypatch):
    found, _ = judged_search(monkeypatch, (0.72, 0.65, 0.5))
    best = found.designs[0]
    assert best is found.symmetric and best.rank == 1 and best.on_bench
    assert len(found.designs) == ASKED.designs + 1
    assert found.lens_count_advice.endswith(f"Best design: {best.name}.")
    assert found.by_lens_count[-1].position == 1
    assert found.symmetry == (
        "The best design is symmetric: its second half is the first turned round, with 1 kind of lens to "
        "buy. The best that is not symmetric: 0.65 as built against 0.72, with 1 kind of lens."
    )
    assert best not in list(found.compared())
    shown = report_of(found)
    assert shown.report.designs[0].title == "Symmetric, 1 kind of lens"
    assert shown.report.designs[0].tie_group == 1
    assert not any(each.title for each in shown.report.designs[1:])
    assert "found 1" in shown.benches and "found 1" in shown.on_bench
    assert "The best design is symmetric" in shown.report.summary
    assert "(symmetric, 1 kind of lens)" in found.table()
    assert found.to_plain()["designs"][0]["is_symmetric"]


def test_the_advice_names_the_first_even_if_a_shorter_one_is_as_good(made_lists, monkeypatch):
    found, _ = judged_search(monkeypatch, (0.705, 0.70, 0.5))
    best = found.designs[0]
    assert best.is_mirror_pair and {each.rank for each in found.designs} == {1}  # a tie
    assert min(each.measures.length_mm for each in found.designs) < best.measures.length_mm
    assert found.lens_count_advice.endswith(f": {best.name}.")


def test_the_worst_is_ranked_last_as_one_row_more(made_lists, monkeypatch):
    found, _ = judged_search(monkeypatch, (0.4, 0.7, 0.5))
    assert [each.is_mirror_pair for each in found.designs] == [False, False, True]
    assert [each.rank for each in found.designs] == [1, 1, 3]
    assert found.symmetry.startswith(
        "The best symmetric relay is number 3 in the list: 0.40 as built against 0.70, with "
    )
    assert "listed as one more" in " ".join(found.covered)


def test_it_gets_the_same_builds_after_the_designs_found(made_lists, monkeypatch):
    found, asked = judged_search(monkeypatch, (0.6, 0.7, 0.5))
    kinds = [(design.kind, design.is_mirror_pair) for design, _, _ in asked]
    place = kinds.index((FOUND, True))
    assert place == kinds.count((FOUND, False)) and all(kind == FOUND for kind, _ in kinds[:place])
    assert {builds for design, builds, _ in asked if design.kind == FOUND} == {30}
    # It may be given up once it is clearly behind, as any of them
    assert asked[place][2].median_strehl == 0.7
    assert found.symmetric.measures.as_built.builds == 30
    assert found.plossls.measures.as_built.builds == relay_search.COMPARED_BUILDS


def test_one_not_judged_before_the_end_stands_behind_those_that_were(made_lists, monkeypatch):
    found, _ = judged_search(monkeypatch, (0.9, 0.7, 0.5), stop_at_symmetric=True)
    assert found.stopped and found.designs[-1] is found.symmetric
    assert found.symmetric.measures.as_built is None
    assert found.symmetry.endswith("in the list, but was not judged as built.")
    shown = report_of(found).report.designs[-1]
    assert shown.value is None and shown.title.startswith("Symmetric")


def test_a_search_stopped_before_it_was_found_says_so(task):
    searched = SearchedRelays({}, [], RelayCoverage(finished=False))
    request = checked_relay(ASKED)
    none, why = relay_search._symmetric(task, searched, None, request, None, [(2, 2)])
    assert none is None and "stopped before" in why


def test_the_same_relay_is_not_listed_twice(result, made_lists, monkeypatch):
    """The search is made to find the symmetric one by itself: that row is marked, none is added."""
    listed = relay_search._checked_designs

    def with_it(*others):
        designs, _together, dropped = listed(*others)
        gaps_mm = [gap + 0.02 for gap in result.symmetric.gaps_mm]
        twin = replace(result.symmetric, is_mirror_pair=False, gaps_mm=gaps_mm)
        return [twin, *designs[: ASKED.designs - 1]], [], dropped

    monkeypatch.setattr(relay_search, "_checked_designs", with_it)
    found = find_scan_relays(ASKED, small_relay_catalog())
    assert len(found.designs) <= ASKED.designs + relay_search.TOGETHER_LISTED
    assert sum(each.is_mirror_pair for each in found.designs) == 1


def test_the_same_lenses_at_other_gaps_are_another_relay(result):
    symmetric = result.symmetric
    first, middle, last = symmetric.gaps_mm
    moved = replace(symmetric, gaps_mm=[first, middle + 2.0, last])  # set for parallel light
    assert relay_search._same_relay(symmetric, [moved]) is moved
    assert (
        relay_search._same_relay(symmetric, [replace(moved, gaps_mm=[first + 2, 9, last])]) is None
    )


def test_it_takes_its_place_by_its_figure_and_only_if_it_is_the_best_symmetric_one(result):
    first = next(each for each in result.designs if not each.is_mirror_pair)
    listed = [with_built(first, median) for median in (0.8, 0.6)]
    for median, place in ((0.9, 0), (0.7, 1), (0.6, 2), (0.5, 2), (None, 2)):
        symmetric = with_built(result.symmetric, median)
        assert relay_search._with_symmetric(listed, symmetric)[place] is symmetric
    known = [with_built(result.symmetric, 0.8), listed[1]]
    assert relay_search._with_symmetric(known, with_built(result.symmetric, 0.7)) is known
    assert len(relay_search._with_symmetric(known, with_built(result.symmetric, 0.9))) == 3
    assert relay_search._with_symmetric(listed, None) is listed


def test_what_symmetry_costs_is_said(result):
    first = result.designs[0]
    parts = [replace(first.parts[0], part_number=name) for name in ("A", "B", "C", "A")]
    best = replace(first, is_mirror_pair=False, parts=parts)
    other = replace(best, parts=[best.parts[0]] * 4, is_mirror_pair=True)

    said = symmetry_sentence([with_built(best, 0.82), with_built(other, 0.7)], "")
    assert said == (
        "The best symmetric relay is number 2 in the list: 0.70 as built against 0.82, with 1 kind of "
        "lens to buy; the first has 3."
    )
    close = symmetry_sentence([with_built(other, 0.72), with_built(best, 0.71)], "")
    assert close.endswith(
        "0.71 as built against 0.72 (too close to tell apart), with 3 different lenses."
    )
    assert symmetry_sentence([with_built(other, 0.72)], "").endswith("with 1 kind of lens to buy.")
    assert symmetry_sentence([best], "None was found") == "None was found."
    assert symmetry_sentence([], "") == ""


def test_a_past_search_with_it_beside_the_designs_still_opens(result):
    """As searches were saved when it stood under "To compare with"."""
    now = report_of(result).report
    (mark,) = (each for each in now.designs if each.title)
    beside = replace(mark, key="symmetric", kind="simple", tie_group=0, title="Best symmetric")
    then = replace(now, designs=now.designs[:1], beside=(beside, *now.beside))
    plain = json.loads(json.dumps(report_to_plain(then)))
    read = report_from_plain(plain)
    assert read.find("symmetric").title == "Best symmetric" and "symmetric" in LIST_ONLY_KEYS


def test_an_odd_number_of_lenses_has_none_and_says_why():
    found = find_scan_relays(
        replace(ASKED, fewest_lenses=3, most_lenses=3, designs=1), small_relay_catalog()
    )
    assert found.symmetric is None and "needs 4 or 6 lenses" in found.symmetry
    if found.designs:
        assert scan_relay_adapter._symmetry_words(found) == ""
        assert found.symmetry in scan_relay_adapter._searched(found)
