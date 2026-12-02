"""Dragging, placing and swapping never overlap concave surfaces at the rim (#58)."""

import pytest

from raycrafter import Bench
from raycrafter.core.gaps import MIN_IMAGE_GAP_MM, minimum_gap_mm, touching_gap_mm
from raycrafter.core.model import FIRST_ELEMENT_MIN_Z, OpticalModel
from raycrafter.core.state import OpticalState

CONCAVE = "LC1715-A"  # plano-concave
CONVEX = "LA1509-A"  # plano-convex


@pytest.fixture
def facing_concaves() -> OpticalModel:
    """Two plano-concave lenses far apart, their concave faces towards each other."""
    model = OpticalModel(add_default_lens=False)
    model.add_lens(CONCAVE)
    model.add_lens(CONCAVE)
    first, second = model.state.elements
    # The catalogue puts the concave face first: turn the left lens round.
    model.flip_lens(0)
    second.z = first.back_z + 60.0
    model.state.image_z = 400.0
    assert touching_gap_mm(first, second) > 1.0
    return model


def assert_no_overlap(state: OpticalState) -> None:
    for front, back in zip(state.elements, state.elements[1:]):
        assert back.z - front.back_z >= touching_gap_mm(front, back) - 1e-9


@pytest.mark.parametrize("dragged_index", [0, 1])
def test_a_dragged_lens_stops_where_the_rims_touch(facing_concaves, dragged_index):
    first, second = facing_concaves.state.elements
    towards_neighbour = second.z - 1.0 if dragged_index == 0 else first.back_z + 1.0
    if dragged_index == 0:
        towards_neighbour = second.z - first.thickness - 0.1

    facing_concaves.move_element(dragged_index, towards_neighbour)

    first, second = facing_concaves.state.elements
    assert second.z - first.back_z == pytest.approx(minimum_gap_mm(facing_concaves.state, 0))


@pytest.mark.parametrize("requested_z", [0.0, 100.0, 120.0, 140.0, 160.0, 200.0])
@pytest.mark.parametrize("kind", ["lens", "aperture"])
def test_a_place_offered_for_a_new_element_is_clear_of_the_rims(facing_concaves, kind, requested_z):
    model = facing_concaves
    new = model.make_lens(CONCAVE) if kind == "lens" else model.make_aperture(0.0)

    new.z = model.free_front_z([new], requested_z)
    model.insert_element(new)

    assert_no_overlap(model.state)


def test_inserting_into_a_concave_face_is_refused(facing_concaves):
    first = facing_concaves.state.elements[0]
    with pytest.raises(ValueError, match="overlap"):
        facing_concaves.insert_element(facing_concaves.make_aperture(first.back_z + 0.1))


def test_an_aperture_dragged_into_a_concave_face_stays_out_of_it(facing_concaves):
    model = facing_concaves
    iris = model.make_aperture(model.state.elements[0].back_z + 30.0)
    model.insert_element(iris)
    for requested_z in [iris.z - step for step in range(1, 40)]:
        model.move_element(model.state.element_index(iris.element_id), requested_z)
        assert_no_overlap(model.state)


@pytest.mark.parametrize("locked", [False, True])
def test_a_held_aperture_stays_out_of_the_concave_faces(facing_concaves, locked):
    model = facing_concaves
    model.set_gap_locked(0, True)
    iris = model.make_aperture(model.state.elements[0].back_z + 30.0)
    model.insert_element(iris)
    first = model.state.elements[0]

    model.move_element(1, first.back_z + 0.1)

    assert iris.z == pytest.approx(first.back_z + touching_gap_mm(first, iris))
    assert_no_overlap(model.state)


def test_a_lens_dragged_past_a_standing_aperture_never_covers_it_with_its_face(facing_concaves):
    model = facing_concaves
    iris = model.make_aperture(model.state.elements[0].back_z + 30.0)
    model.insert_element(iris)
    lens = model.state.elements[-1]
    start_z = lens.z
    for step in range(1, 90):
        model.move_element(model.state.element_index(lens.element_id), start_z - step)
        assert_no_overlap(model.state)


def test_swapping_widens_the_gap_that_comes_to_face_concave_surfaces():
    model = OpticalModel(add_default_lens=False)
    model.add_lens(CONCAVE)  # concave face first
    model.add_lens(CONCAVE)
    model.flip_lens(1)  # concave faces outwards: the two may touch
    first, second = model.state.elements
    second.z = first.back_z
    model.state.image_z = 400.0
    needed_mm = touching_gap_mm(second, first)
    assert needed_mm > 1.0

    model.move_element(0, first.z + 150.0)

    assert model.state.elements[0] is second
    assert first.z - second.back_z == pytest.approx(needed_mm)
    assert_no_overlap(model.state)


def test_a_swap_with_no_room_for_the_wider_gap_is_not_made():
    model = OpticalModel(add_default_lens=False)
    model.add_lens(CONCAVE)
    model.add_lens(CONCAVE)
    model.flip_lens(1)
    first, second = model.state.elements
    first.z = FIRST_ELEMENT_MIN_Z  # no room in front, nor behind
    second.z = first.back_z
    model.state.source_z = first.z
    model.state.image_z = second.back_z + MIN_IMAGE_GAP_MM

    model.move_element(0, 300.0)

    assert model.state.elements[0] is first and model.state.elements[1] is second
    assert_no_overlap(model.state)


def test_a_new_element_added_at_the_end_is_clear_of_a_concave_face():
    model = OpticalModel(add_default_lens=False)
    model.add_lens(CONCAVE)
    model.flip_lens(0)
    model.add_lens(CONCAVE)
    model.add_aperture(5.0)
    assert_no_overlap(model.state)


def test_a_bench_that_already_overlaps_can_be_edited_but_not_made_worse(facing_concaves):
    model = facing_concaves
    first, second = model.state.elements
    second.z = first.back_z + 0.5  # as an imported design may be

    model.move_element(1, first.back_z + 0.1)  # closer: held
    assert second.z - first.back_z == pytest.approx(0.5)
    model.move_element(0, first.z - 0.2)  # apart: allowed
    assert second.z - first.back_z == pytest.approx(0.7)


def test_scripts_cannot_move_a_lens_into_a_concave_neighbour():
    bench = Bench(empty=True)
    bench.add_lens(CONCAVE)
    bench.add_lens(CONCAVE)
    bench.flip_lens(0)

    bench.move_element(1, 0.0)

    assert_no_overlap(bench.state())
