"""Bought beam expanders and custom tunable lenses are one part each: light sent back through them, own
designs with them, and their errors (#639)."""

import copy
from dataclasses import replace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import (
    relay_search,
    return_pass,
    return_pass_edits,
    sealed_parts,
    tolerances,
    tunable_lens,
)
from raycrafter.core.beam_expander_parts import BEAM_MM, collimating_focus_mm
from raycrafter.core.beam_expander_parts import build as build_expander
from raycrafter.core.model import OpticalModel
from raycrafter.core.own_design import on_a_bench, own_lenses
from raycrafter.core.own_design_adapter import judge
from raycrafter.core.own_design_judged import relay_judged
from raycrafter.core.perturbation import perturbed
from raycrafter.core.quick_builds import errors_of
from raycrafter.core.relay_request import RelayRequest, checked_relay
from raycrafter.core.search_forms import EXPANDER, TUBE_LENS
from raycrafter.core.source_forms import COLLIMATOR
from raycrafter.core.state import Instrument, OpticalState
from raycrafter.core.tolerance_coverage import checked_parts
from raycrafter.core.tolerance_terms import error_terms
from tests.return_pass_benches import check_exact, tools_for_empty_bench
from tests.test_unit.test_own_design import ONE_COLOUR, values_of
from tests.test_unit.test_return_pass_optics import traced

EXPANDER_KIND, LENS_KIND = "beam_expander", "tunable_lens"
GBE05 = {"part": "GBE05-A", "focus_mm": 0.3}
ETL = {"power_dpt": 2.0}
SEALED = [(EXPANDER_KIND, GBE05), (LENS_KIND, ETL), (LENS_KIND, {"facing": "membrane_last"})]
X, Y = np.array([0.0, 0.8, -0.6, 0.0]), np.array([0.0, 0.0, 0.3, 0.9])
SAME_MM = 1e-9


def sent_back(kind: str, inputs: dict, um: float = 0.5876):
    """A part, and a flat mirror 25 mm behind it that sends the light back through it."""
    tools = tools_for_empty_bench()
    tools.model.set_field_values(0, {"wavelength_nm": 1000.0 * um, "diameter_mm": 2.0})
    tools.model.add_instrument(kind, inputs)
    tools.add_mirror(incidence_deg=0.0)
    tools.model.set_gap(1, 25.0)
    tools.send_light_back(2)
    return tools


def rays(state: OpticalState, um: float = 0.5876, scale: float = 1.0) -> np.ndarray:
    return np.array(traced(state, scale * X, scale * Y, start_z=state.elements[0].z - 20.0, um=um))


def as_ordinary_elements(state: OpticalState) -> OpticalState:
    """The same elements, belonging to nothing, the way back not the twin of anything."""
    plain = copy.deepcopy(state)
    plain.elements = [replace(each, assembly_id=None) for each in plain.elements]
    plain.instruments, plain.assembly_names, plain.return_passes = {}, {}, []
    return plain


# ------------------------------------------------------------------------------- light sent back


@pytest.mark.parametrize(("kind", "inputs"), SEALED)
def test_light_goes_back_through_a_sealed_part_as_through_its_elements(kind, inputs):
    """The same elements placed by hand, each turned round and as far behind the mirror."""
    state = sent_back(kind, inputs).model.state
    check_exact(state)
    assert len(state.elements) == 5
    by_hand = as_ordinary_elements(state)
    mirror_z = state.elements[2].z
    for twin, first in ((3, 1), (4, 0)):
        element = state.elements[first]
        z = 2.0 * mirror_z - element.back_z
        by_hand.elements[twin] = replace(
            element,
            z=z,
            flipped=not element.flipped,
            element_id=by_hand.elements[twin].element_id,
            assembly_id=None,
        )
    assert rays(state) == pytest.approx(rays(by_hand), abs=SAME_MM)


@pytest.mark.parametrize("part", ["GBE02-A", "GBE05-B", "GBE20-C"])
def test_a_collimated_beam_comes_back_from_an_expander_as_it_went_in(part):
    """Afocal there and back: a flat mirror behind it returns each ray to its own height, parallel."""
    nm = {"A": 543.0, "B": 780.0, "C": 1064.0}[part[-1]]
    focus_mm = round(collimating_focus_mm(part, nm), 3)
    state = sent_back(EXPANDER_KIND, {"part": part, "focus_mm": focus_mm}, nm / 1000.0).model.state
    state.image_z = state.elements[-1].back_z + 20.0
    scale = 0.3 * BEAM_MM[part[:5]]
    x, y, l, m = rays(state, nm / 1000.0, scale)  # noqa: E741
    assert np.hypot(x - scale * X, y - scale * Y).max() < 0.02
    assert np.hypot(l, m).max() < 1e-3


@pytest.mark.parametrize(
    ("kind", "inputs", "changes"),
    [
        (EXPANDER_KIND, GBE05, {"focus_mm": -0.4}),
        (LENS_KIND, ETL, {"power_dpt": -1.5}),
        (LENS_KIND, ETL, {"facing": "membrane_last"}),  # its two elements change places
    ],
)
def test_an_edit_of_the_part_goes_to_both_passes(kind, inputs, changes):
    edited = sent_back(kind, inputs).model
    edited.set_instrument_inputs(0, changes)
    check_exact(edited.state)
    fresh = sent_back(kind, {**inputs, **changes}).model
    for model in (edited, fresh):
        model.state.image_z = model.state.elements[-1].back_z + 50.0
    assert rays(edited.state) == pytest.approx(rays(fresh.state), abs=SAME_MM)


def test_a_part_met_twice_is_read_back_from_a_file(tmp_path):
    tools = sent_back(EXPANDER_KIND, GBE05)
    tools.model.save_project(str(tmp_path / "back.raycrafter"))
    again = tools_for_empty_bench()
    again.model.load_project(str(tmp_path / "back.raycrafter"))
    check_exact(again.model.state)
    assert again.model.state.return_passes and again.model.state.instruments
    assert rays(again.model.state) == pytest.approx(rays(tools.model.state), abs=SAME_MM)


def test_light_goes_back_through_all_of_a_part_or_none_of_it():
    tools = tools_for_empty_bench()
    tools.add_lens("AC254-100-A")
    tools.model.add_instrument(EXPANDER_KIND, GBE05)
    tools.add_mirror(incidence_deg=0.0)
    state = tools.model.state
    assert return_pass.how_far_back(state, 3) == ([1, 0], None)
    with pytest.raises(ValueError, match="only a piece of a part"):
        tools.model.send_light_back(3, 2)
    tools.model.send_light_back(3, 1)
    check_exact(tools.model.state)


def test_deleting_the_part_where_it_is_met_again_removes_all_of_it():
    model = sent_back(LENS_KIND, ETL).model
    model.delete_element(4)
    assert [type(each).__name__ for each in model.state.elements] == ["PlacedMirror"]
    assert not model.state.instruments and not model.state.return_passes


def test_other_instruments_and_cage_cubes_are_still_met_once():
    model = OpticalModel(empty=True)
    model.add_instrument("relay_4f", {})
    problem = return_pass.element_problem(model.state, model.state.elements[0])
    assert problem is not None and "detach it first" in problem
    # A cube cannot be taken apart either, so it is not said
    model = OpticalModel(empty=True)
    model.add_instrument("cage_cube", {})
    problem = return_pass.element_problem(model.state, model.state.elements[0])
    assert problem is not None and "only once" in problem and "detach" not in problem


# ------------------------------------------------------------------------------------ own designs


def expander_design(bench: Bench, **changes):
    values = {**values_of(EXPANDER), **ONE_COLOUR, "in_mm": 2.0, "out_mm": 10.0, **changes}
    return judge(EXPANDER, values, bench.state(), None, False)


def bought_expander(part: str = "GBE05-B", nm: float = 780.0) -> Bench:
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=2.0, wavelength_nm=nm)
    bench.add_instrument(EXPANDER_KIND, 30.0, part=part)
    return bench


def test_a_bought_expander_of_ones_own_is_one_part_and_its_bench_has_its_focus():
    result = expander_design(bought_expander())
    (part,) = result.design.parts
    assert (part.part_number, part.maker) == ("GBE05-B", "Thorlabs")
    assert part.what == "beam expander, 5\N{MULTIPLICATION SIGN}"
    state = result.bench
    ((assembly_id, recipe),) = state.instruments.items()
    assert recipe.kind == EXPANDER_KIND and recipe.inputs["part"] == "GBE05-B"
    assert {each.assembly_id for each in state.elements} == {assembly_id}
    # Its inputs say where the search has set its focus
    built = build_expander(recipe.inputs)
    gap_mm = state.elements[1].z - state.elements[0].back_z
    assert gap_mm == pytest.approx(built[1].z - built[0].back_z, abs=1e-9)
    assert any("the focus of the GBE05-B" in fact.detail for fact in result.design.facts)
    # and it can be changed on that bench
    model = OpticalModel(empty=True)
    model.state = copy.deepcopy(state)
    model.set_instrument_inputs(0, {"focus_mm": 0.5})
    assert model.state.elements[1].z - model.state.elements[0].back_z == pytest.approx(
        gap_mm + 0.5 - float(recipe.inputs["focus_mm"])
    )


def test_the_gaps_of_a_part_are_not_its_own_designs():
    """An expander, its lens behind it: two parts with one gap between them."""
    bench = bought_expander("GBE05-A", 543.0)
    bench.add_lens("AC254-100-A", front_z_mm=150.0)
    own = own_lenses(bench.state())
    assert [each.part_number for each in own.parts] == ["GBE05-A", "AC254-100-A"]
    assert own.name == "GBE05-A + AC254-100-A"
    model = on_a_bench(own, wavelength_nm=543.0)
    assert len(model.state.instruments) == 1
    assert [len(part) for part in sealed_parts.parts(model.state)] == [2, 1]


def test_an_own_tube_lens_with_a_tunable_lens_keeps_it_one_part():
    bench = Bench(empty=True)
    bench.add_instrument(LENS_KIND, 150.0, power_dpt=0.0)
    bench.add_lens("ACT508-200-B", front_z_mm=180.0)
    result = judge(TUBE_LENS, values_of(TUBE_LENS), bench.state(), None, False)
    assert len(result.design.parts) == 2
    assert result.design.parts[0].gap_after_mm is not None
    assert [recipe.kind for recipe in result.bench.instruments.values()] == [LENS_KIND]


def test_a_tunable_lens_alone_is_no_expander():
    bench = Bench(empty=True)
    bench.add_instrument(LENS_KIND, 30.0, power_dpt=2.0)
    with pytest.raises(ValueError):
        expander_design(bench)


def test_a_focus_beyond_the_ring_is_refused():
    state = copy.deepcopy(bought_expander().state())
    state.elements[1].z += 9.0
    with pytest.raises(ValueError, match="would need a focus of"):
        sealed_parts.with_focus_as_set(state, 0)


# ---------------------------------------------------------------------------------------- errors


def toleranced(kind: str, inputs: dict, as_one: bool = False) -> OpticalState:
    model = OpticalModel(empty=True)
    model.add_instrument(kind, inputs)
    model.set_tolerances(assemblies_as_one=as_one)
    return model.state


@pytest.mark.parametrize("as_one", [False, True])
@pytest.mark.parametrize(("kind", "inputs"), SEALED)
def test_a_sealed_part_has_the_errors_of_its_mount_and_no_others(kind, inputs, as_one):
    state = toleranced(kind, inputs, as_one)
    terms = error_terms(state, [])
    found = {term.error: term.tolerance for term in terms if term.element_index != -1}
    assert found == pytest.approx(
        {
            "decentre_x_mm": state.tolerances.decentre_mm,
            "decentre_y_mm": state.tolerances.decentre_mm,
            "tilt_x_deg": state.tolerances.tilt_deg,
            "tilt_y_deg": state.tolerances.tilt_deg,
        }
    )
    assert len({term.element_index for term in terms if term.element_index != -1}) == 1
    (row,) = [each for each in checked_parts(state, terms, []) if each.element_index != -1]
    assert set(row.tried) == set(found) and not row.is_taken_as_perfect


def test_a_part_off_the_axis_is_the_light_off_it_the_other_way():
    """Moved as one body by d, it does to light what it does in its place to light moved by -d."""
    state = toleranced(EXPANDER_KIND, GBE05)
    ((body, _),) = {(t.element_index, "") for t in error_terms(state, []) if t.element_index != -1}
    state.image_z = state.elements[-1].back_z + 20.0
    moved = perturbed(state, errors_of([(body, "decentre_x_mm")], np.array([0.15])))
    there = dict(start_z=state.elements[0].z - 20.0, um=0.543)
    x, y, l, m = traced(moved, X, Y, **there)  # noqa: E741
    x_0, y_0, l_0, m_0 = traced(state, X - 0.15, Y, **there)
    assert np.array([x - 0.15, y, l, m]) == pytest.approx(np.array([x_0, y_0, l_0, m_0]), abs=1e-9)


def test_ones_own_tolerance_of_a_part_is_that_of_the_whole_and_what_is_inside_is_refused():
    state = toleranced(EXPANDER_KIND, GBE05)
    tolerances.set_element_tolerances(state, 1, decentre_mm=0.03)
    found = {term.error: term.tolerance for term in error_terms(state, [])}
    assert found["decentre_x_mm"] == pytest.approx(0.03)
    with pytest.raises(ValueError, match="only how it is mounted"):
        tolerances.set_element_tolerances(state, 0, wedge_deg=0.1)
    tolerances.set_element_tolerances(state, 0, reset=True)
    found = {term.error: term.tolerance for term in error_terms(state, [])}
    assert found["decentre_x_mm"] == pytest.approx(state.tolerances.decentre_mm)


def test_a_part_met_twice_is_off_as_one_on_both_passes():
    state = sent_back(EXPANDER_KIND, GBE05).model.state
    terms = [
        term
        for term in error_terms(state, [])
        if "decentre" in term.error and term.element_index != -1
    ]
    assert len(terms) == 2  # x and y, of the whole part
    body = terms[0].element_index
    moved = perturbed(state, errors_of([(body, "decentre_y_mm")], np.array([0.1])))
    off_mm = [
        moved.misalignments[each.element_id].decentre_y_mm
        for index, each in enumerate(moved.elements)
        if index != 2
    ]
    assert off_mm == pytest.approx([0.1] * 4)


def test_the_note_of_the_search_says_what_was_focused():
    bench = bought_expander()
    bench.set_instrument_inputs(0, focus_mm=1.0)
    notes = " ".join(expander_design(bench).design.notes)
    assert "The GBE05-B is focused" in notes


def test_a_sealed_part_can_be_placed_where_light_passes_twice():
    """The ghost at the pointer shows it met again; any other instrument is refused there."""
    tools = tools_for_empty_bench()
    tools.add_lens("AC254-100-A")
    tools.add_mirror(incidence_deg=0.0)
    tools.set_gap(0, 250.0)
    tools.send_light_back(1)
    state = tools.model.state
    recipe = Instrument(LENS_KIND, {**tunable_lens.KIND.default_inputs(), "power_dpt": 2.0})
    front_z = state.elements[0].back_z + 50.0
    elements = tunable_lens.build(recipe.inputs)
    seen = return_pass_edits.preview_placement(state, elements, front_z, 1e3, recipe)
    assert seen.problem is None and len(seen.met_again) == 2
    for element in reversed(elements):
        element.z += front_z - elements[0].z
    tools.model.insert_instrument(recipe, elements)
    check_exact(tools.model.state)
    assert len(tools.model.state.elements) == 7
    other = Instrument("relay_4f", {})
    refused = return_pass_edits.preview_placement(state, elements, front_z, 1e3, other)
    assert refused.front_z is None and "met only once" in refused.problem


def test_a_collimator_of_ones_own_with_a_tunable_lens_stands_as_its_inputs_say():
    """It is judged turned round, as a lens that focuses, and put on the bench turned back."""
    bench = Bench(empty=True)
    bench.add_lens("ACT508-200-B", front_z_mm=150.0)
    bench.flip_lens(0)
    bench.add_instrument(LENS_KIND, 180.0, power_dpt=1.0)
    result = judge(COLLIMATOR, values_of(COLLIMATOR), bench.state(), None, False)
    assert [part.turned for part in result.design.parts] == [True, False]
    ((_, recipe),) = result.bench.instruments.items()
    built = tunable_lens.build(recipe.inputs)
    assert [each.name for each in result.bench.elements[1:]] == [each.name for each in built]
    assert [each.flipped for each in result.bench.elements[1:]] == [each.flipped for each in built]
    assert result.bench.elements[1].locked_to_next


def test_a_relay_with_a_tunable_lens_in_its_scan_lens_is_set_between_its_halves():
    """Its halves are counted in parts, and the gap that is set is that between two elements."""
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=4.0, wavelength_nm=920.0)
    bench.add_lens("AC254-050-B", 50.0)
    bench.add_instrument("tunable_lens", 75.0)
    bench.add_lens("AC508-200-B", 330.0)
    request = checked_relay(
        RelayRequest(
            back_aperture_mm=16.0,
            field_deg=3.0,
            wavelengths_nm=(920.0,),
            scan_focal_mm=(40.0, 60.0),
            tube_focal_mm=(160.0, 240.0),
        )
    )
    for asked in (request, replace(request, next_mirror="plain")):
        design = relay_judged(own_lenses(bench.state()), asked)
        assert design.scan_count == 2 and len(design.parts) == 3
        relay_search._put_on_bench([design], asked)
        for version in design.on_bench:
            state = version.state
            first = next(n for n, each in enumerate(state.elements) if each.assembly_id is not None)
            assert state.elements[first + 1].assembly_id is not None
            inside = state.elements[first + 1].z - state.elements[first].back_z
            assert inside == pytest.approx(
                design.state.elements[2].z - design.state.elements[1].back_z
            )
            if asked is request:
                assert state.tolerances.compensator_gaps == [state.elements[first + 1].element_id]
