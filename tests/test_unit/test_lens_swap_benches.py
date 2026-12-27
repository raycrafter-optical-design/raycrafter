"""Swapping a lens (#593) with other things on the bench: a fold, a scanner, a tilted plate, an
objective, a black box, a cylinder, a medium, the stop on the lens itself. Each must find a lens
no worse than the present one, and give the listed figures once it is applied, or be refused."""

import copy
import math

import pytest

from raycrafter import Bench
from raycrafter.core import examples
from raycrafter.core.correction_collar import has_collar
from raycrafter.core.design_check import check_design
from raycrafter.core.design_fingerprint import design_fingerprint
from raycrafter.core.design_request import COLLIMATE_SOURCE, EXPAND, RELAY, DesignRequest
from raycrafter.core.fold_mirrors import make_mirror
from raycrafter.core.gap_optimisation import FOCUS
from raycrafter.core.gap_search import GapChange
from raycrafter.core.gaps import MIN_IMAGE_GAP_MM, SOURCE_GAP_INDEX, air_gaps, minimum_gap_mm
from raycrafter.core.lens_shapes import LensShapeTable
from raycrafter.core.lens_swap import _LensSwap, find_better_lenses
from raycrafter.core.lens_swap_bench import apply_lens_swap
from raycrafter.core.lens_swap_first_order import BenchFirstOrder
from raycrafter.core.lens_swap_request import LensSwapRequest, complete_request, swap_problem
from raycrafter.core.lens_swap_sieve import QuickTrace
from raycrafter.core.placement import make_lens
from raycrafter.core.state import BeamField, ObjectPoint, OpticalState, PlacedLens
from raycrafter.lenscatalog.catalog import LensCatalog
from raycrafter.lenscatalog.vendors import load_catalog
from tests.return_pass_benches import double_pass_bench
from tests.test_unit.test_black_box_part import bench as black_box_bench
from tests.test_unit.test_cylinders import plano_convex
from tests.test_unit.test_lens_swap import expander, lens


def table_of(*parts: str) -> LensShapeTable:
    catalog = load_catalog()
    return LensShapeTable(LensCatalog([catalog.find(part) for part in parts]))


def with_a_fold() -> OpticalState:
    state = expander()
    state.elements.insert(1, make_mirror(180.0))
    return state


def with_a_tilted_plate() -> OpticalState:
    bench = Bench(empty=True)
    bench._tools.model.state = expander()
    bench.add_window(330.0)
    bench.set_plate_tilt(2, 30.0)
    return bench._state()


def with_the_stop_on_the_lens() -> OpticalState:
    state = expander()
    state.elements[1].is_stop = True
    return state


def with_a_medium_and_a_locked_gap() -> OpticalState:
    state = expander()
    state.elements[0].medium_after = "Water"
    state.elements.append(lens("LB1757-A", 330.0))
    state.elements[1].locked_to_next = True
    state.image_z = 450.0
    return state


def with_a_cylinder() -> OpticalState:
    state = expander()
    state.fields = state.fields[:1]
    state.elements.append(plano_convex(True, z=330.0))
    return state


def with_a_beam_off_the_axis() -> OpticalState:
    state = expander()
    state.fields = [
        BeamField(diameter_mm=4.0, wavelength_nm=wavelength_nm, angle_deg=angle_deg)
        for wavelength_nm in (486.0, 656.0)
        for angle_deg in (0.0, 0.5)
    ]
    return state


def with_locked_gaps_on_both_sides() -> OpticalState:
    """The lens moves with a lens in front of it and one behind it: only the gap in front of the
    three may change."""
    state = expander()
    state.elements.insert(1, lens("LB1757-A", 270.0))
    state.elements[2].z = 290.0
    state.elements.append(lens("LA1433-A", 320.0))
    state.elements[1].locked_to_next = state.elements[2].locked_to_next = True
    state.image_z = 450.0
    return state


BENCHES = {
    "a fold": (with_a_fold, 2, (1,)),
    "a tilted plate": (with_a_tilted_plate, 1, (0,)),
    "the stop on it": (with_the_stop_on_the_lens, 1, (0,)),
    "a medium and a locked gap": (with_a_medium_and_a_locked_gap, 1, (0,)),
    "locked gaps on both sides": (with_locked_gaps_on_both_sides, 2, (0,)),
    "a cylinder": (with_a_cylinder, 1, (0,)),
    "several fields": (with_a_beam_off_the_axis, 1, (0,)),
}


def check_it(state: OpticalState, asked: LensSwapRequest, table: LensShapeTable):
    """Search, and apply every lens of the list."""
    before = copy.deepcopy(state)
    result = find_better_lenses(state, asked, table=table)
    assert state == before
    assert result.designs[0].check.order <= result.present.check.order
    assert result.present.check.order <= result.before.order
    request = result.request.design_request()
    for each in result.designs:
        applied = copy.deepcopy(state)
        entry = None if each.is_present_lens else load_catalog().find(each.part_number)
        new = None if entry is None else make_lens(entry)
        element_index = asked.element_index
        apply_lens_swap(
            applied, request, element_index, new, each.flipped, each.changes, result.design
        )
        check = check_design(applied, request)
        assert check.quality == each.check.quality and check.length_mm == each.check.length_mm
        assert check.rays_through == each.check.rays_through
    return result


@pytest.mark.parametrize("name", BENCHES)
def test_a_swap_with_other_things_on_the_bench(name):
    make, element_index, gap_indices = BENCHES[name]
    asked = LensSwapRequest(element_index, EXPAND, gap_indices)
    result = check_it(make(), asked, table_of("AC508-150-A", "ACA254-150-A"))
    assert len(result.designs) >= 3


def test_locked_gaps_keep_their_length_with_every_lens():
    state = with_locked_gaps_on_both_sides()
    kept_mm = [gap.width_mm for gap in air_gaps(state)][1:3]
    result = find_better_lenses(
        state, LensSwapRequest(2, EXPAND, (0,)), table=table_of("AC508-150-A", "ACA254-150-A")
    )
    for each in result.designs:
        applied = copy.deepcopy(state)
        new = None if each.is_present_lens else make_lens(load_catalog().find(each.part_number))
        request = result.request.design_request()
        apply_lens_swap(applied, request, 2, new, each.flipped, each.changes, result.design)
        assert [gap.width_mm for gap in air_gaps(applied)][1:3] == pytest.approx(kept_mm)
        assert applied.elements[1].locked_to_next and applied.elements[2].locked_to_next
    with pytest.raises(ValueError, match="This gap is locked"):
        find_better_lenses(state, LensSwapRequest(2, EXPAND, (1,)))


def test_a_lens_found_with_a_shorter_smallest_gap_can_be_applied():
    """The image plane stays, and the thicker lens leaves 0.2 mm between the lenses. The default
    smallest gap (0.5 mm) was asked for when it was applied, and it was refused."""
    state = expander()
    state.elements = [lens("LA1509-A", 100.0), lens("LA1509-A", 120.0)]
    first, second = state.elements
    new = make_lens(load_catalog().find("AC254-100-A"))
    thicker_mm = (new.back_z - new.z) - (second.back_z - second.z)
    assert thicker_mm > 1.0
    second.z = first.back_z
    least_mm = minimum_gap_mm(state, 0)
    second.z = first.back_z + least_mm + thicker_mm + 0.2
    state.image_z = second.back_z + MIN_IMAGE_GAP_MM
    image_z = state.image_z
    changes = [GapChange(0, first.element_id, least_mm + thicker_mm + 0.2, least_mm + 0.2)]
    request = DesignRequest(FOCUS, (0,))
    apply_lens_swap(state, request, 1, new, True, changes, design_fingerprint(state))
    assert state.elements[1].part_number == "AC254-100-A" and state.image_z == image_z
    assert air_gaps(state)[0].width_mm == pytest.approx(least_mm + 0.2, abs=0.01)


def test_the_light_of_a_light_guide():
    """Its cones run along the axis, not to the first lens; the quick trace must know it."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-050-A", front_z_mm=60.0)
    bench.add_lens("AC254-100-A", front_z_mm=160.0)
    bench.set_light_guide(True, diameter_mm=1.0, numerical_aperture=0.1)
    state = bench._state()
    state.source_gap_locked = False
    asked = LensSwapRequest(1, RELAY, (SOURCE_GAP_INDEX, 0, 1), 2.0)
    parts = table_of("AC254-100-A", "ACA254-100-A", "LA1509-A")
    search = _LensSwap(state, complete_request(state, asked), None, None, parts)
    judged = [each for each in search.sift().candidates if each.starts]
    trial = search.searcher(judged[0], search.asked).evaluate(judged[0].starts[0])
    assert judged[0].quick == pytest.approx(trial.quality, rel=0.03)
    found = check_it(state, asked, parts)
    assert math.isnan(found.gdd_fs2)  # as a guide is not one field
    assert "fs²" not in found.in_words(found.designs[0])


def test_a_lens_that_the_light_meets_twice_is_refused():
    state = double_pass_bench(behind=False).model.state
    lens_index = next(i for i, each in enumerate(state.elements) if isinstance(each, PlacedLens))
    assert "meets a lens twice" in swap_problem(state, lens_index)


def test_an_objective_or_a_black_box_is_refused():
    bench = Bench(empty=True)
    bench.add_objective(10.0, 0.3)
    assert "datasheet objective" in swap_problem(bench._state(), 0)
    assert "black-box" in swap_problem(black_box_bench(0.0), 0)


def test_the_published_cousa_is_refused_but_the_tube_lens_in_front_of_it_is_not():
    state = examples.two_photon_cousa()
    del state.elements[:2]  # the galvos: a swap needs lenses on one axis
    cousa = next(number for number, each in enumerate(state.elements) if has_collar(each))
    assert "An objective is not swapped" in swap_problem(state, cousa)
    assert swap_problem(state, cousa - 1) is None
    request = complete_request(state, LensSwapRequest(cousa - 1))
    QuickTrace(BenchFirstOrder(state, request.design_request(), cousa - 1), frozenset())


def test_the_scan_lens_of_a_galvo_pair():
    state = examples.galvo_pair_scan_tube_catalogue()
    index = next(i for i, each in enumerate(state.elements) if each.name == "AC508-100-A")
    state.elements[index].locked_to_next = False
    if state.elements[index].assembly_id is not None:
        with pytest.raises(ValueError, match="part of an assembly"):
            find_better_lenses(state, LensSwapRequest(index))
        return
    asked = LensSwapRequest(index, COLLIMATE_SOURCE, (index,))
    result = check_it(state, asked, table_of("AC508-100-A", "AC508-100-B", "AC254-100-A"))
    assert any("scanned beams cross" in note for note in result.notes())


def test_the_tube_lens_of_a_datasheet_objective():
    bench = Bench(empty=True)
    bench.add_objective(10.0, 0.3, front_z_mm=50.0)
    bench.add_lens("AC254-200-A", front_z_mm=150.0)
    state = bench._state()
    state.source_z = state.elements[0].z - 10.0
    state.fields = [ObjectPoint(height_y_mm=each, numerical_aperture=0.3) for each in (0.0, 0.2)]
    bench.autofocus()
    result = check_it(
        bench._state(),
        LensSwapRequest(1, focal_lengths_mm=(150.0, 250.0)),
        table_of("AC254-200-A", "ACA254-200-A", "LA1708-A"),
    )
    assert result.request.magnification == pytest.approx(20.0, rel=0.02)
    assert result.better
