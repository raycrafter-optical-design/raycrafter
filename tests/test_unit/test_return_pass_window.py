"""Tests of what the window asks the core about a return pass (#588) before and while it changes it:
why it cannot, how far back, where a new part would go, why a drag stops, and what is drawn once.
"""

import copy

import numpy as np
import pytest

from raycrafter.core import return_pass, return_pass_edits
from raycrafter.core.analysis import trace_fast
from raycrafter.core.folded_drawing import folded_drawing
from raycrafter.core.key_planes import moving_with
from raycrafter.core.scene import build_scene
from raycrafter.core.state import PlacedAperture
from tests.return_pass_benches import double_pass_bench, relay_with_mirror, tools_for_empty_bench

MIRROR = 3  # of the relay: 0 iris, 1 and 2 lenses, 3 mirror; then 4 and 5 again, and 6 a lens


@pytest.fixture
def one_way():
    tools = tools_for_empty_bench()
    relay_with_mirror(tools)
    return tools


@pytest.fixture
def two_ways():
    return double_pass_bench()


def test_the_reason_asked_first_is_the_reason_given(one_way):
    state = one_way.model.state
    assert return_pass.send_back_problem(state, MIRROR) is None
    for index in (0, 1, 2, 4):  # not mirrors
        reason = return_pass.send_back_problem(state, index)
        assert reason is not None
        with pytest.raises(ValueError) as refusal:
            return_pass.send_light_back(state, index)
        assert str(refusal.value) == reason
    one_way.send_light_back(MIRROR)
    assert "already" in return_pass.send_back_problem(one_way.model.state, MIRROR)


def test_a_mirror_with_nothing_in_front_cannot_send_the_light_back():
    tools = tools_for_empty_bench()
    tools.add_mirror(incidence_deg=0.0)
    assert "nothing in front" in return_pass.send_back_problem(tools.model.state, 0)


def test_every_element_offered_can_be_gone_back_through(one_way):
    reachable, problem = return_pass.how_far_back(one_way.model.state, MIRROR)
    assert (reachable, problem) == ([2, 1, 0], None)
    for first in reachable:
        return_pass.send_light_back(copy.deepcopy(one_way.model.state), MIRROR, first)


def test_the_light_goes_no_further_back_than_an_objective():
    tools = tools_for_empty_bench()
    tools.add_objective(focal_length_mm=20.0, numerical_aperture=0.3)
    tools.add_lens("AC254-100-A")
    tools.add_mirror(incidence_deg=0.0)
    reachable, problem = return_pass.how_far_back(tools.model.state, 2)
    assert reachable == [1]
    assert "one way only" in problem


@pytest.mark.parametrize("dragged", range(7))
def test_what_is_said_to_move_with_an_element_is_what_moves(two_ways, dragged):
    state = two_ways.model.state
    before = {element.element_id: element.z for element in state.elements}
    said = {state.elements[index].element_id for index in moving_with(state, dragged)}
    two_ways.model.move_element(dragged, state.elements[dragged].z + 1.0)
    moved = {
        element.element_id
        for element in state.elements
        if abs(element.z - before[element.element_id]) > 1e-9
    }
    assert moved == said


@pytest.mark.parametrize("part", ["AC254-050-A", "LA1509-A"])
def test_a_new_lens_goes_where_the_preview_shows_it(two_ways, part):
    """At places all along the bench: the same front, met twice or once, and refused alike."""
    state = two_ways.model.state
    met_twice_somewhere = met_once_somewhere = False
    for pointed_z in np.linspace(state.elements[0].z - 40.0, state.elements[-1].back_z + 60.0, 45):
        trial = copy.deepcopy(two_ways.model)
        lens = trial.make_lens(part, 0.0)
        front_z = return_pass_edits.first_pass_front_z(state, pointed_z, lens.thickness)
        before = copy.deepcopy(trial.state)
        preview = return_pass_edits.preview_placement(
            trial.state, [lens], front_z, max_back_z=trial.state.image_z + 1000.0
        )
        assert trial.state == before  # it only looks
        assert lens.z == 0.0
        if preview.front_z is None:
            continue
        lens.z = preview.front_z
        trial.insert_element(lens)
        placed = next(e for e in trial.state.elements if e.element_id == lens.element_id)
        # The bench may shift as a whole, so places are measured from the mirror
        places = return_pass.layout(trial.state)
        shift = trial.state.elements[places.mirror].z - state.elements[MIRROR].z
        assert placed.z - shift == pytest.approx(preview.front_z)
        index = trial.state.elements.index(placed)
        assert return_pass.is_met_twice(trial.state, index) == bool(preview.met_again)
        if preview.met_again:
            twin = trial.state.elements[places.twin(index)]
            assert twin.z - shift == pytest.approx(preview.met_again[0].z)
            assert twin.flipped == preview.met_again[0].flipped
        met_twice_somewhere |= bool(preview.met_again)
        met_once_somewhere |= not preview.met_again
    assert met_twice_somewhere
    assert met_once_somewhere


def test_a_drag_says_why_the_return_pass_holds_it(two_ways):
    state = two_ways.model.state
    before = copy.deepcopy(state)
    beyond_the_mirror = state.elements[6].z
    assert return_pass_edits.drag_refusal(state, 2, beyond_the_mirror)
    assert return_pass_edits.drag_refusal(state, 2, state.elements[2].z - 1.0) is None
    assert state == before  # asking moves nothing
    two_ways.release_return_pass()
    assert return_pass_edits.drag_refusal(two_ways.model.state, 2, beyond_the_mirror) is None


def traced(state):
    """The rays of the bench and its open apertures, as the folded drawing takes them."""
    trace = trace_fast(state)
    return trace.paths, trace.aperture_open_diameters_mm


def test_a_part_met_twice_is_drawn_once_where_the_light_is_folded(two_ways):
    state = two_ways.model.state
    apertures = sum(isinstance(element, PlacedAperture) for element in state.elements)
    assert apertures == 1
    with_return = build_scene(state)
    drawn_folded = folded_drawing(state, *traced(state))
    two_ways.release_return_pass()
    released = build_scene(two_ways.model.state)
    assert len(released.objects) == len(with_return.objects) + 2
    released_folded = folded_drawing(two_ways.model.state, *traced(two_ways.model.state))
    assert len(released_folded.elements) == len(drawn_folded.elements) + 2
