"""Swapping a lens for a better one from the catalogue (#593): which lenses are tried, that the best
is found, that what is listed is what the bench then does, and what is refused."""

import copy
import functools
from dataclasses import replace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import lens_swap, lens_swap_sifting, tolerances
from raycrafter.core.assemblies import make_assembly
from raycrafter.core.design_check import check_design
from raycrafter.core.design_fingerprint import design_fingerprint
from raycrafter.core.design_request import COLLIMATE_SOURCE, EXPAND, FOCUS_TO_SPOT, RELAY
from raycrafter.core.dispersion import compute_dispersion
from raycrafter.core.gap_search import optimise_gaps
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.lens_shape_arrays import surface_arrays
from raycrafter.core.lens_shapes import NO_LONGER_SOLD, LensShapeTable
from raycrafter.core.lens_swap import _LensSwap, find_better_lenses
from raycrafter.core.lens_swap_bench import DOES_NOT_FIT, apply_lens_swap, put_lens
from raycrafter.core.lens_swap_builds import SAME_STREHL
from raycrafter.core.lens_swap_first_order import (
    BenchFirstOrder,
    index_of,
    matrices_of_shapes,
    matrix_of_surfaces,
)
from raycrafter.core.lens_swap_request import (
    LensSwapRequest,
    complete_request,
    swap_problem,
)
from raycrafter.core.lens_swap_result import BY_BUILDS
from raycrafter.core.lens_swap_sieve import QuickTraceUnavailable
from raycrafter.core.lens_swap_sifting import (
    BEHIND_THE_LEADERS,
    TOO_SMALL,
    WRONG_MAGNIFICATION,
    Candidate,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.placement import make_lens, make_paraxial_lens
from raycrafter.core.state import BeamField, ObjectPoint, OpticalState
from raycrafter.lenscatalog.catalog import LensCatalog
from raycrafter.lenscatalog.vendors import load_catalog

COLOURS_NM = (486.0, 555.0, 656.0)
PARTS = (
    "AC508-150-A",  # the present lens of the expander
    "AC254-150-A",
    "ACA254-150-A",  # the best in its place, turned round
    "47643",  # the best of Edmund Optics
    "LA1433-A",  # a plano-convex singlet, f = 150 mm
    "AC254-100-A",  # gives another magnification
    "AC254-100-B",  # the same shape, coated for the near infrared
    "AC254-050-A",
    "LB1757-A",
)


@functools.cache
def small_table() -> LensShapeTable:
    catalog = load_catalog()
    return LensShapeTable(LensCatalog([catalog.find(part) for part in PARTS]))


def lens(part: str, z: float, flipped: bool = False):
    placed = make_lens(load_catalog().find(part), z)
    placed.flipped = flipped
    return placed


def expander(second: str = "AC508-150-A") -> OpticalState:
    """3x: 6 mm beams of three colours through f = 50 and 150 mm, not adjusted."""
    return OpticalState(
        elements=[lens("AC254-050-A", 100.0), lens(second, 280.0)],
        fields=[BeamField(diameter_mm=6.0, wavelength_nm=each) for each in COLOURS_NM],
        image_z=400.0,
    )


def relay() -> OpticalState:
    """2x: points 0 and 2 mm off the axis."""
    state = OpticalState(
        elements=[lens("AC254-050-A", 50.0, True), lens("AC254-100-A", 200.0)],
        fields=[ObjectPoint(height_y_mm=each, numerical_aperture=0.05) for each in (0.0, 2.0)],
        source_z=0.0,
        image_z=290.0,
    )
    state.source_gap_locked = False
    return state


ASKED = LensSwapRequest(1, EXPAND, (0,), 3.0)


@functools.cache
def expander_result():
    state = expander()
    before = copy.deepcopy(state)
    result = find_better_lenses(state, ASKED, table=small_table())
    assert state == before  # nothing changes until one is chosen
    return result


# ---------------------------------------------------------------- first-order optics


def test_the_matrices_of_the_elements_are_those_of_their_surfaces():
    """Measured with two rays on the bench, worked out from the surfaces, and from the table."""
    state = expander()
    state.elements[1].flipped = True
    state.elements[0].medium_after = "Water"
    request = replace(ASKED).design_request()
    bench = BenchFirstOrder(state, request, 1)
    water = index_of("Water", 486.0)
    assert bench.wavelength_nm == 486.0 and water > 1.3
    for index, (in_front, behind) in enumerate(((1.0, water), (water, 1.0))):
        surfaces = state.elements[index].surfaces_in_use()
        expected = matrix_of_surfaces(surfaces, 486.0, in_front, behind)
        np.testing.assert_allclose(bench.matrices[index], expected, rtol=1e-4, atol=1e-5)
    table = small_table()
    shape = table.shapes[table.number_of(load_catalog().find("AC508-150-A"))]
    arrays = surface_arrays([shape, shape], [486.0], [True, False])
    found = matrices_of_shapes(arrays, 0, water, 1.0)
    np.testing.assert_allclose(found[0], bench.matrices[1], rtol=1e-4, atol=1e-5)
    assert np.linalg.det(found[1]) == pytest.approx(water)


@pytest.mark.parametrize("task", [EXPAND, RELAY])
def test_the_first_order_gaps_do_the_task(task):
    """Set on the bench, they give the magnification asked for by the full check, and a focus or
    nearly parallel light."""
    state = expander() if task == EXPAND else relay()
    gaps, wanted = ((0,), 2.96) if task == EXPAND else ((SOURCE_GAP_INDEX, 0, 1), 2.0)
    request = LensSwapRequest(1, task, gaps, wanted).design_request()
    bench = BenchFirstOrder(state, request, 1)
    present = state.elements[1]
    fit = bench.solve(
        bench.matrices[1][None], np.array([present.thickness]), np.array([present.semi_aperture])
    )[0]
    assert fit.magnification_miss < 0.02 and 0.1 < fit.share_of_lens < 0.8
    put_lens(state, request, 1, None, False, fit.starts[0])
    check = check_design(state, request)
    assert check.magnification == pytest.approx(wanted, rel=0.02)
    assert check.quality < (1000.0 if task == EXPAND else 60.0)


# ------------------------------------------------------------------------ the search


def test_it_finds_the_best_lens_of_a_small_table():
    result = expander_result()
    names = [each.name for each in result.designs]
    assert names[0] == "ACA254-150-A, turned round"
    assert result.designs[0].check.quality == pytest.approx(22.45, rel=0.01)
    in_builds = [each.builds.middle for each in result.designs]  # near the diffraction limit (#626)
    assert in_builds == sorted(in_builds, reverse=True)
    assert all(not each.check.missed for each in result.designs)
    assert result.left_out[WRONG_MAGNIFICATION] >= 2
    assert any("Tried" in note and "lens shapes" in note for note in result.notes())


def test_the_present_lens_is_listed_with_its_gaps_set_again():
    """What the gaps gain, and what turning it round gains, is not put down to a new lens."""
    result = expander_result()
    own = optimise_gaps(expander(), ASKED.design_request())
    assert result.present.check.quality == pytest.approx(own.after.quality, rel=0.01)
    assert result.present.check.quality < 0.1 * result.before.quality
    turned = [each for each in result.designs if each.is_present_lens and each.turned_round]
    assert len(turned) == 1 and turned[0].rank < result.present.rank
    few = find_better_lenses(expander(), replace(ASKED, designs=1), table=small_table())
    assert [each.is_present_lens for each in few.designs] == [False, True, True]
    assert result.present not in result.better and turned[0] in result.better


def test_what_is_listed_is_what_the_bench_does_once_it_is_applied():
    result = expander_result()
    catalog = load_catalog()
    for each in result.designs:
        state = expander()
        new = None if each.is_present_lens else make_lens(catalog.find(each.part_number))
        request = result.request.design_request()
        apply_lens_swap(state, request, 1, new, each.flipped, each.changes, result.design)
        assert check_design(state, request) == each.check
        assert state.elements[1].name == each.part_number
        assert state.elements[1].flipped == each.flipped


def test_the_magnification_is_held_where_the_gaps_can():
    """Two gaps of a relay give exactly 2x with the lens it is made for; one gap gives an expander
    whatever magnification the lenses make, and the design says so."""
    catalog = load_catalog()
    parts = ("AC254-100-A", "LA1509-A")
    table = LensShapeTable(LensCatalog([catalog.find(part) for part in parts]))
    told = []
    asked = LensSwapRequest(1, RELAY, (0, 1), 2.0)
    result = find_better_lenses(relay(), asked, table=table, on_best=told.append)
    for each in result.designs:
        assert each.check.magnification == pytest.approx(2.0, rel=3e-4) and not each.notes
    assert any("held at 2x where the gaps allow it" in note for note in result.notes())
    assert not any("do not have it exactly" in note for note in result.notes())
    best = result.designs[0]
    assert (told[-1].name, told[-1].quality) == (best.name, best.check.quality)

    off = [each for each in expander_result().designs if each.notes]
    assert off and all("% off" in each.notes[0] for each in off)
    assert all(abs(each.check.magnification / 3.0 - 1.0) > 0.001 for each in off)


def test_the_best_design_at_the_edge_of_the_held_magnification_is_kept():
    """Its full check has it a trace further off than the search did: it was refused, and the lens
    was listed with a starting point (19.5 µm in place of 15.9)."""
    state = relay()
    request = complete_request(state, LensSwapRequest(1, RELAY, (0, 1), 2.0))
    search = _LensSwap(state, request, None, None, small_table())
    candidate = Candidate(load_catalog().find("35996"), flipped=True)
    search.search_fully(candidate)
    assert candidate.check.quality < 16.5
    assert candidate.check.magnification == pytest.approx(2.0, rel=2.1e-4)


@pytest.mark.parametrize(
    ("focal_length_mm", "wider"),
    [(105.0, (50.0, 400.0)), (200.0, None), (370.0, (100.0, 800.0))],
)
def test_a_best_lens_near_an_end_of_the_range_names_a_wider_one(focal_length_mm, wider):
    result = expander_result()
    asked = replace(result.request, focal_lengths_mm=(100.0, 400.0))
    best = replace(result.designs[0], focal_length_mm=focal_length_mm, is_present_lens=False)
    changed = replace(result, request=asked, designs=(best, *result.designs[1:]))
    assert changed.wider_focal_lengths_mm == wider
    assert any("near the end of the range" in note for note in changed.notes()) == bool(wider)
    narrow = replace(asked, focal_lengths_mm=(0.9 * focal_length_mm, 1.1 * focal_length_mm))
    assert replace(changed, request=narrow).wider_focal_lengths_mm is None


def test_a_few_lenses_of_every_kind_are_tried_first_without_a_quick_trace(monkeypatch):
    """So that a search stopped after a minute has a good one, whatever kind the present one is."""

    def unavailable(*_arguments):
        raise QuickTraceUnavailable

    monkeypatch.setattr(lens_swap_sifting, "QuickTrace", unavailable)
    monkeypatch.setattr(lens_swap_sifting, "FIRST_OF_EACH_KIND", 1)
    state = expander()
    request = complete_request(state, ASKED)
    kinds = [
        each.part.category
        for each in _LensSwap(state, request, None, None, small_table()).sift().candidates
    ]
    different = len(set(kinds))
    assert different >= 3 and len(set(kinds[:different])) == different
    of_present = kinds[different:].count("Achromats")
    assert of_present and set(kinds[different : different + of_present]) == {"Achromats"}


# ------------------------------------------------------------------------ the quick trace


def quick_fits(state, asked: LensSwapRequest, table: LensShapeTable):
    """Every candidate that passes the sifting, judged by the quick trace, and the search."""
    search = _LensSwap(state, complete_request(state, asked), None, None, table)
    return search, search.sift().candidates


def relay_with_every_gap_free(part: str = "LA1509-A") -> OpticalState:
    state = relay()
    state.elements[1] = lens(part, 200.0)
    return state


def test_the_quick_trace_measures_as_the_search_does():
    """Points off the axis are aimed at the first lens, which moves with the gap in front of it."""
    state = relay_with_every_gap_free()
    state.elements[0].medium_after = "Water"
    catalog = load_catalog()
    parts = ("AC254-100-A", "ACA254-100-A", "AL2550-A", "LA1509-A")
    table = LensShapeTable(LensCatalog([catalog.find(part) for part in parts]))
    asked = LensSwapRequest(1, RELAY, (SOURCE_GAP_INDEX, 0, 1), 2.0)
    search, candidates = quick_fits(state, asked, table)
    compared = 0
    for candidate in candidates:
        if candidate.starts:
            trial = search.searcher(candidate, search.asked).evaluate(candidate.starts[0])
            if trial is not None and trial.limits_mm.max() <= 0.0:
                assert candidate.quick == pytest.approx(trial.quality, rel=0.03)
                compared += 1
    assert compared >= 4


def test_the_quick_trace_foretells_what_a_search_finds():
    """For an expander it takes out what the gap will: how far the light is from collimated."""
    search, candidates = quick_fits(expander(), ASKED, small_table())
    compared = 0
    for candidate in candidates:
        search.search_briefly(candidate, 1)
        if candidate.check is not None and not candidate.check.missed:
            assert candidate.quick == pytest.approx(candidate.check.quality, rel=0.2)
            compared += 1
    assert compared >= 4


def test_a_start_a_hair_over_a_rim_is_searched_from():
    """The best place of this lens has the light at its rim, and the start there is 0.06 mm over it.
    It was put behind starts in a poorer valley (28 µm), and the lens was not listed."""
    state = relay_with_every_gap_free()
    state.fields = [
        ObjectPoint(height_y_mm=height_mm, numerical_aperture=0.05, wavelength_nm=wavelength_nm)
        for height_mm in (0.0, 2.0, 4.0)
        for wavelength_nm in COLOURS_NM
    ]
    table = LensShapeTable(LensCatalog([load_catalog().find("AC254-060-A")]))
    asked = LensSwapRequest(1, RELAY, (SOURCE_GAP_INDEX, 0, 1), 2.0)
    search, candidates = quick_fits(state, asked, table)
    candidate = next(each for each in candidates if not each.flipped)
    for starts in (candidate.starts, None):  # by the quick trace, and without it
        tried = replace(candidate, starts=starts and list(starts))
        search.search_briefly(tried, 1)
        assert tried.check.quality < 8.6


def test_a_lens_whose_first_search_misses_the_target_is_searched_again_at_once(monkeypatch):
    """35996 in a three-lens expander does as well as the best, but the start that looks best ends
    at 2.85x. It came 44th of 45 after that, got no second look, and was not listed."""
    monkeypatch.setattr(lens_swap, "SECOND_LOOK", 0)
    monkeypatch.setattr(lens_swap, "SPARE", -1)  # nor the full search
    state = expander()
    state.elements.insert(1, lens("AC254-100-A", 180.0))
    state.elements[2].z, state.image_z = 320.0, 500.0
    table = LensShapeTable(LensCatalog([load_catalog().find("35996")]))
    asked = LensSwapRequest(1, EXPAND, (0, 1), 3.0, designs=1)
    result = find_better_lenses(state, asked, table=table)
    best = result.designs[0]
    assert best.name == "35996, turned round" and best.check.quality < 125.0
    assert not best.searched_fully and not best.check.missed


def test_only_the_leaders_of_the_quick_trace_are_searched(monkeypatch):
    monkeypatch.setattr(lens_swap_sifting, "LEADERS", 2)
    monkeypatch.setattr(lens_swap_sifting, "LEADERS_FOR_EACH_LISTED", 0)
    result = find_better_lenses(expander(), ASKED, table=small_table())
    assert result.candidates == 2 and result.left_out[BEHIND_THE_LEADERS] >= 1
    assert result.designs[0].name == "ACA254-150-A, turned round"
    assert any(BEHIND_THE_LEADERS in note for note in result.notes())


# ------------------------------------------------------------------------ the list


def test_the_full_search_ends_once_it_gains_nothing(monkeypatch):
    """It takes most of the time, and hardly betters a lens that had its second look."""
    monkeypatch.setattr(lens_swap, "NO_GAIN_IN_A_ROW", 1)
    monkeypatch.setattr(lens_swap, "NEXT_TO_NOTHING", 1.0)  # whatever it gains is too little
    asked = LensSwapRequest(1, RELAY, (0, 1), 2.0)
    catalog = load_catalog()
    parts = [catalog.find(part) for part in ("AC254-100-A", "ACA254-100-A", "LA1509-A")]
    result = find_better_lenses(relay(), asked, table=LensShapeTable(LensCatalog(parts)))
    others = [each for each in result.designs if not each.is_present_lens]
    assert len(others) > 1 and sum(each.searched_fully for each in others) == 1
    assert result.present.searched_fully


def test_designs_as_good_share_a_rank():
    result = expander_result()
    first, second = result.designs[:2]
    assert (second.rank == 1) == (second.builds.middle >= first.builds.middle - SAME_STREHL)
    ranks = [each.rank for each in result.designs]
    assert ranks == sorted(ranks) and ranks[0] == 1


def test_more_lenses_as_good_as_those_listed_are_told_of():
    result = replace(expander_result(), as_good_not_listed=7)
    assert any("at least 7 more lenses, not listed, are as good" in each for each in result.notes())
    few = find_better_lenses(expander(), replace(ASKED, designs=1), table=small_table())
    others = [each for each in expander_result().designs if not each.is_present_lens]
    best = others[0].check.quality
    assert few.as_good_not_listed == sum(each.check.quality <= 1.02 * best for each in others) - 1


def test_a_design_in_words_says_what_it_gains_and_costs():
    result = expander_result()
    assert BY_BUILDS in result.notes()
    best = result.designs[0]
    said = result.in_words(best)
    less = 100.0 * (1.0 - best.check.quality / result.present.check.quality)
    assert f"{less:.0f} % less than the present lens" in said
    assert "mm longer" in said or "mm shorter" in said
    assert "% of the light" in said and "fs² (present lens" in said
    applied = expander()
    new = make_lens(load_catalog().find(best.part_number))
    request = result.request.design_request()
    apply_lens_swap(applied, request, 1, new, best.flipped, best.changes, result.design)
    middle = COLOURS_NM.index(result.gdd_wavelength_nm)  # as in the other searches
    assert middle == 1
    assert best.gdd_fs2 == pytest.approx(compute_dispersion(applied, middle).gdd_fs2)
    assert "no longer sold" in result.in_words(replace(best, discontinued=True))
    assert len(result.table().splitlines()) == len(result.designs) + 1


def test_a_poor_lens_is_replaced_by_the_good_one_of_a_relay():
    """A plano-convex singlet in place of the achromat of a 2x relay, two gaps free."""
    catalog = load_catalog()
    table = LensShapeTable(LensCatalog([catalog.find(p) for p in ("LA1509-A", "AC254-100-A")]))
    asked = LensSwapRequest(1, RELAY, (0, 1), 2.0)
    best = optimise_gaps(relay(), asked.design_request())
    poor = relay()
    poor.elements[1] = lens("LA1509-A", 200.0)
    result = find_better_lenses(poor, asked, table=table)
    assert result.designs[0].part_number == "AC254-100-A"
    assert result.designs[0].check.quality < 1.02 * best.after.quality
    assert result.present.check.quality > 1.3 * result.designs[0].check.quality


def test_one_lens_that_focuses_a_beam_has_only_the_gap_behind_it():
    """Autofocus's own gap; lenses of another focal length would be other designs."""
    state = OpticalState(
        elements=[lens("LA1509-A", 50.0)],
        fields=[BeamField(diameter_mm=10.0, wavelength_nm=each) for each in COLOURS_NM],
        image_z=150.0,
    )
    request = complete_request(state, LensSwapRequest(0))
    assert (request.task, request.gap_indices) == (FOCUS_TO_SPOT, (0,))
    assert request.focal_lengths_mm == pytest.approx((90.0, 110.0), rel=0.02)
    result = find_better_lenses(state, LensSwapRequest(0), table=small_table())
    assert result.designs[0].part_number == "AC254-100-A"
    assert not result.designs[0].turned_round
    assert result.designs[0].check.quality < 0.2 * result.present.check.quality


def test_gaps_that_are_not_to_change_keep_their_length():
    """Only the first gap may change: the image plane, and the way from the object, stay."""
    state = relay()
    asked = LensSwapRequest(0, RELAY, (0,), 2.0)
    result = find_better_lenses(state, asked, table=small_table())
    for each in result.designs:
        applied = copy.deepcopy(state)
        new = None if each.is_present_lens else make_lens(load_catalog().find(each.part_number))
        request = result.request.design_request()
        apply_lens_swap(applied, request, 0, new, each.flipped, each.changes, result.design)
        assert applied.elements[0].z - applied.source_z == pytest.approx(50.0, abs=1e-9)
        assert applied.image_z == 290.0


def test_stopped_it_lists_the_best_so_far():
    count = 0

    def stop() -> bool:
        nonlocal count
        count += 1
        return count > 260

    result = find_better_lenses(expander(), ASKED, stop=stop, table=small_table())
    assert result.stopped and result.candidates_searched < result.candidates
    assert "stopped" in result.notes()[0]
    assert result.present.check.quality <= result.before.quality
    at_once = find_better_lenses(expander(), ASKED, stop=lambda: True, table=small_table())
    assert [each.name for each in at_once.designs] == ["AC508-150-A"]
    assert at_once.present.check == at_once.before
    notes = " ".join(at_once.notes())
    assert "before the present lens had its gaps set again" in notes
    assert "No better lens was found" not in notes


def test_suppliers_only_and_preferred():
    only = replace(ASKED, suppliers=("Edmund Optics",))
    result = find_better_lenses(expander(), only, table=small_table())
    others = [each for each in result.designs if not each.is_present_lens]
    assert {each.supplier for each in others} == {"Edmund Optics"}
    preferred = replace(ASKED, preferred_supplier="Edmund Optics", preference_margin_percent=10.0)
    result = find_better_lenses(expander(), preferred, table=small_table())
    assert result.designs[0].part_number == "47643"  # 3 % behind the best
    with pytest.raises(ValueError, match="no supplier 'Edmunds': there are Edmund Optics, Thor"):
        find_better_lenses(expander(), replace(ASKED, suppliers=("Edmunds",)), table=small_table())


def test_a_part_no_longer_sold_is_offered_only_if_that_is_allowed():
    catalog = load_catalog()
    assert catalog.find("AC508-200-A").discontinued
    parts = ("AC508-200-A", "AC254-200-A", "LA1708-A")
    table = LensShapeTable(LensCatalog([catalog.find(part) for part in parts]))

    def search(present: str, allowed: bool):
        state = OpticalState(
            elements=[lens(present, 50.0)],
            fields=[BeamField(diameter_mm=10.0, wavelength_nm=each) for each in COLOURS_NM[:2]],
            image_z=250.0,
        )
        asked = LensSwapRequest(0, FOCUS_TO_SPOT, allow_discontinued=allowed)
        return find_better_lenses(state, asked, table=table)

    without = search("LA1708-A", False)
    assert "AC508-200-A" not in [each.part_number for each in without.designs]
    assert without.left_out[NO_LONGER_SOLD] == 1
    marked = [each for each in search("LA1708-A", True).designs if each.discontinued]
    assert {each.part_number for each in marked} == {"AC508-200-A"}
    present = search("AC508-200-A", False).present  # the bench has it
    assert present.part_number == "AC508-200-A" and present.discontinued


def test_lenses_too_small_for_the_light_are_left_out():
    state = expander()
    for light in state.fields:
        light.diameter_mm = 9.5  # 28.5 mm at the second lens
    result = find_better_lenses(state, ASKED, table=small_table())
    assert result.left_out[TOO_SMALL] >= 2
    assert all(each.is_present_lens for each in result.designs)
    assert sum(result.present.check.rays_through) >= sum(result.before.rays_through)


def test_a_lens_that_does_not_fit_between_locked_gaps():
    """The gaps beside the lens are to stay; a biconvex lens would touch neither neighbour's rim,
    but a lens with a hollow face would overlap one."""
    state = expander()
    state.elements[1].z = state.elements[0].back_z  # they touch
    request = LensSwapRequest(0, EXPAND, (0,)).design_request()
    state.elements.insert(0, lens("AC254-050-A", 100.0 - 9.0, True))
    state.elements[0].z = state.elements[1].z - state.elements[0].thickness
    hollow = lens("LC1715-A", 0.0)
    with pytest.raises(ValueError, match=DOES_NOT_FIT):
        put_lens(state, replace(request, gap_indices=(1,)), 1, hollow, False)


# ------------------------------------------------------------ what hangs on the lens


def test_what_hangs_on_the_lens_stays():
    model = OpticalModel(empty=True)
    model.state = expander()
    state = model.state
    old = state.elements[1]
    old.label, old.is_stop = "Second", True
    state.elements[0].locked_to_next = False
    state.elements[1].locked_to_next = True
    state.elements.append(lens("LB1757-A", 330.0))
    state.image_z = 500.0
    tolerances.set_element_tolerances(state, 1, decentre_mm=0.02)
    result = expander_result()
    best = result.designs[0]
    request = LensSwapRequest(1, EXPAND, (0,)).design_request()
    behind_mm = state.elements[2].z - old.back_z
    new = make_lens(load_catalog().find(best.part_number))
    model.apply_lens_swap(
        request, 1, new, best.flipped, best.changes, design_fingerprint(model.state)
    )
    now = model.state.elements[1]
    assert (now.name, now.is_stop, now.locked_to_next) == ("Second", True, True)
    assert now.part_number == best.part_number and now.element_id == old.element_id
    assert model.state.tolerances.element_tolerances[now.element_id].decentre_mm == 0.02
    assert model.state.elements[2].z - now.back_z == pytest.approx(behind_mm)


def test_it_is_refused_once_the_design_has_changed_or_the_lens_is_in_an_assembly():
    result = expander_result()
    best = result.designs[0]
    new = make_lens(load_catalog().find(best.part_number))
    asked = result.request.design_request(), 1, new, best.flipped, best.changes, result.design
    changed = expander()
    changed.fields[0].diameter_mm = 5.0
    joined = expander()
    make_assembly(joined, 0, 1)
    for state, reason in ((changed, "has changed since"), (joined, "part of an assembly")):
        before = copy.deepcopy(state)
        with pytest.raises(ValueError, match=reason):
            apply_lens_swap(state, *asked)
        assert state == before


# ------------------------------------------------------------------- what is refused


def test_lenses_that_cannot_be_swapped_are_refused_with_the_reason():
    state = expander()
    catalog = load_catalog()
    cylinder = next(each for each in catalog.values() if each.rectangle_mm is not None)
    state.elements.append(make_lens(cylinder, 350.0))
    assert "cylindrical or rectangular" in swap_problem(state, 2)
    assert "no element 7" in swap_problem(state, 7)
    assert swap_problem(state, 1) is None
    make_assembly(state, 0, 1)
    assert "part of an assembly" in swap_problem(state, 1)

    bench = Bench(empty=True)
    bench.add_window(3.0, 25.0)
    assert "does not focus light" in swap_problem(bench._state(), 0)
    bench.add_aperture(10.0)
    assert "Only a lens" in swap_problem(bench._state(), 1)


def test_a_lens_that_decides_what_light_is_sent_is_refused():
    """With fields that fill the stop, a smaller lens got a narrower beam, and won by it."""
    state = expander()
    state.fields_fill_stop = True
    for stop, reason in ((1, "which is this lens"), (0, None)):
        for number, element in enumerate(state.elements):
            element.is_stop = number == stop
        problem = swap_problem(state, 1)
        assert problem is None if reason is None else reason in problem
    assert "which is this lens" in swap_problem(state, 0)
    state.elements[0].is_stop, state.elements[1].is_stop = False, True
    assert "which is behind this lens" in swap_problem(state, 0)
    state.fields_fill_stop = False
    assert swap_problem(state, 0) is None


def test_the_kind_of_a_lens_that_is_not_in_the_catalogue_is_refused_before_the_search():
    state = expander()
    state.elements[1] = make_paraxial_lens(150.0, 290.0)
    told = []
    with pytest.raises(ValueError, match="its kind is not known"):
        find_better_lenses(
            state, replace(ASKED, same_kind=True), lambda _f, text: told.append(text), None,
            small_table(),
        )  # fmt: skip
    assert told == ["Checking the design as it is"]


def test_an_ideal_lens_can_be_swapped_for_a_real_one():
    state = expander()
    state.elements[1] = make_paraxial_lens(150.0, 290.0)
    result = find_better_lenses(state, ASKED, table=small_table())
    real = [each for each in result.designs if not each.is_present_lens]
    assert real[0].name == "ACA254-150-A, turned round"


def test_the_task_is_asked_for_where_it_cannot_be_told():
    state = expander()
    state.elements[1].z = 160.0  # far from parallel, and no focus on the image plane
    with pytest.raises(ValueError, match="say which task"):
        complete_request(state, LensSwapRequest(1))
    with pytest.raises(ValueError, match="Only object points can be relayed"):
        complete_request(state, LensSwapRequest(1, RELAY))
    state = expander()
    state.elements[0].locked_to_next = True
    with pytest.raises(ValueError, match="None of the gaps beside this lens can change: this gap"):
        complete_request(state, LensSwapRequest(1, COLLIMATE_SOURCE))
    with pytest.raises(ValueError, match="a shortest and a longest"):
        complete_request(state, LensSwapRequest(1, focal_lengths_mm=(200.0, 100.0)))


def test_the_magnification_now_is_the_one_to_reach():
    state = expander()
    state.elements[1].flipped = True
    state.elements[1].z = state.elements[0].back_z + 183.722
    request = complete_request(state, LensSwapRequest(1))
    assert request.task == EXPAND and request.gap_indices == (0,)
    assert request.magnification == pytest.approx(2.972, abs=0.01)
    assert request.focal_lengths_mm is None  # first-order optics leaves out what cannot reach it
