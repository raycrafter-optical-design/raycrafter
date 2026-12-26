"""With "Lock focus" on, the image plane is not in the way of what is moved (``image_gives_way``)."""

import copy

import pytest

from raycrafter.core.model import OpticalModel
from tests.act508 import act508_model

SHORT_WORKING_DISTANCE = "NIKON-CFI75-LWD16XW-JP2005189732-EX1"  # 1.9 mm to its focus


def refocus(model: OpticalModel) -> None:
    """What the window does after an edit with "Lock focus" on, but for its view's edge."""
    try:
        model.autofocus(move_source=False)
    except ValueError:
        pass


def in_focus(model: OpticalModel) -> OpticalModel:
    """The model with its focus locked and the image plane in focus."""
    model.focus_is_locked = True
    refocus(model)
    return model


@pytest.fixture
def objective() -> OpticalModel:
    """The objective with its back aperture to a parallel beam."""
    model = OpticalModel(empty=True)
    model.add_lens(SHORT_WORKING_DISTANCE)
    model.flip_lens(0)
    return in_focus(model)


@pytest.mark.parametrize("by_mm", [50.0, -50.0, 400.0])
def test_one_step_takes_the_last_lens_where_it_is_wanted(objective, by_mm):
    lens = objective.state.elements[0]
    gap_mm, wanted_z = objective.state.image_z - lens.back_z, lens.z + by_mm
    assert gap_mm < 3.0
    objective.move_element(0, wanted_z)
    assert lens.z == pytest.approx(wanted_z)
    assert objective.state.image_z - lens.back_z >= 1.0
    refocus(objective)
    assert objective.state.image_z - lens.back_z == pytest.approx(gap_mm, abs=1e-6)


def test_a_place_that_is_asked_for_exactly_is_reached_too(objective):
    objective.move_to(0, 180.0)
    assert objective.state.elements[0].z == pytest.approx(180.0)


def test_without_lock_focus_the_lens_still_stops_at_the_image_plane(objective):
    objective.focus_is_locked = False
    image_z = objective.state.image_z
    objective.move_element(0, 180.0)
    assert objective.state.image_z == image_z
    assert objective.state.elements[0].back_z == pytest.approx(image_z - 1.0)
    with pytest.raises(ValueError, match="no room"):
        objective.move_to(0, 180.0)


def test_a_locked_gap_to_the_image_plane_is_left_to_the_lock(objective):
    objective.state.image_gap_locked = True
    gap_mm = objective.state.image_z - objective.state.elements[0].back_z
    objective.move_element(0, 180.0)
    assert objective.state.elements[0].z == pytest.approx(180.0)
    assert objective.state.image_z - objective.state.elements[0].back_z == pytest.approx(gap_mm)


def test_the_image_plane_goes_back_if_it_is_still_behind_else_goes_along():
    """Before anything is focused: what is left where there is no focus."""
    model = act508_model()
    model.focus_is_locked = True
    lens = model.state.elements[0]
    image_z = lens.back_z + 60.0
    model.state.image_z = image_z
    model.move_element(0, lens.z + 40.0)
    assert model.state.image_z == image_z
    model.move_element(0, lens.z + 40.0)
    assert model.state.image_z == pytest.approx(lens.back_z + 20.0)


def test_a_refused_move_changes_nothing(objective):
    objective.append_element(objective.make_paraxial_lens(50.0))
    before = copy.deepcopy(objective.state)
    with pytest.raises(ValueError, match="no room"):
        objective.move_to(1, before.elements[0].z + 40.0)  # inside the objective
    assert objective.state.image_z == before.image_z
    assert [each.z for each in objective.state.elements] == [each.z for each in before.elements]


def test_a_lens_goes_through_the_focus_of_the_one_before_it():
    """A relay: a lens may stand anywhere, and the focus is then found anew."""
    model = in_focus(act508_model())
    model.append_element(model.make_paraxial_lens(50.0))
    model.move_element(1, 500.0)
    assert model.state.elements[1].z == pytest.approx(500.0)
    refocus(model)
    distance_mm = 500.0 - (model.state.elements[0].back_z + 190.0)  # about; the focus is 1/f - 1/d
    assert model.state.image_z == pytest.approx(500.0 + 1 / (1 / 50 - 1 / distance_mm), abs=2.0)


def _iris(model):
    return model.make_aperture(0.0, 20.0)


def _fold_mirror(model):
    return model.make_mirror(0.0)


def _window(model):
    return model.make_window()


def _cube(model):
    return model.make_cube()


@pytest.mark.parametrize("make", [_iris, _fold_mirror, _window, _cube])
def test_what_does_not_focus_stops_in_front_of_a_real_focus(make):
    model = act508_model()
    part = make(model)
    part.z = model.state.elements[0].back_z + 40.0
    model.insert_element(part)
    in_focus(model)
    image_z = model.state.image_z
    for _ in range(3):
        model.move_element(1, image_z + 80.0)
        refocus(model)
        assert model.state.elements[1].back_z == pytest.approx(image_z - 1.0, abs=1e-3)
        assert model.state.image_z == pytest.approx(image_z, abs=1e-3)


@pytest.mark.parametrize("make", [_iris, _fold_mirror, _window, _cube])
def test_what_stands_behind_a_beam_expander_is_not_held_by_the_image_plane(make):
    """The image plane just follows the last element there: nothing could be moved at all."""
    model = OpticalModel(empty=True)
    model.append_element(model.make_paraxial_lens(50.0))
    model.insert_element(model.make_paraxial_lens(150.0, model.state.elements[0].z + 200.0))
    part = make(model)
    part.z = model.state.last_back_z() + 10.0
    model.insert_element(part)
    in_focus(model)
    index = 2
    assert model.state.image_z == pytest.approx(model.state.elements[index].back_z + 1.0)
    wanted_z = model.state.elements[index].z + 70.0
    model.move_element(index, wanted_z)
    assert model.state.elements[index].z == pytest.approx(wanted_z)


def test_an_iris_or_mirror_behind_the_last_lens_is_no_obstacle_to_it(objective):
    """They stay where they are, and the lens and its focus go past them."""
    lens = objective.state.elements[0]
    objective.set_source_gap_locked(False)  # the source plane is to stay in front of the mirror
    objective.state.image_z = lens.back_z + 60.0
    for part, z in ((_iris(objective), 20.0), (_fold_mirror(objective), 40.0)):
        part.z = lens.back_z + z
        objective.insert_element(part)
    in_focus(objective)
    order = objective.move_element(0, 250.0)
    assert lens.z == pytest.approx(250.0)
    assert order == [1, 2, 0]
    refocus(objective)
    assert objective.state.image_z - lens.back_z < 3.0


def test_with_water_behind_the_lens(objective):
    objective.set_gap_medium(0, "water")
    refocus(objective)
    lens = objective.state.elements[0]
    gap_mm = objective.state.image_z - lens.back_z
    objective.move_element(0, 160.0)
    refocus(objective)
    assert lens.z == pytest.approx(160.0) and lens.medium_after == "WATER"
    assert objective.state.image_z - lens.back_z == pytest.approx(gap_mm, abs=1e-6)


def test_a_window_swapped_with_the_last_lens_leaves_it_where_it_is_wanted(objective):
    window = objective.make_window(z=objective.state.elements[0].z - 20.0)
    objective.insert_element(window)
    refocus(objective)
    objective.move_element(1, objective.state.elements[1].z + 60.0)
    assert objective.state.elements[1].z == pytest.approx(160.0)


def test_with_a_named_detector_on_the_image_plane(objective):
    objective.set_detector(part_number="PMT5101/M")
    objective.move_element(0, 160.0)
    assert objective.state.elements[0].z == pytest.approx(160.0)


@pytest.fixture
def sent_back() -> OpticalModel:
    """A lens met twice, a flat mirror 100 mm behind it, and the focus of the way back."""
    model = OpticalModel(empty=True)
    model.append_element(model.make_paraxial_lens(150.0))
    mirror = model.make_mirror(200.0, incidence_deg=0.0)
    model.insert_element(mirror)
    model.send_light_back(1)
    return in_focus(model)


def test_the_parts_of_a_return_pass_move_in_one_step_too(sent_back):
    state = sent_back.state
    assert [type(each).__name__ for each in state.elements] == [
        "PlacedLens",
        "PlacedMirror",
        "PlacedLens",
    ]
    refocus(sent_back)
    for index, by_mm in ((1, 60.0), (1, -40.0), (0, -30.0), (0, 30.0), (2, 25.0)):
        wanted_z = state.elements[index].z + by_mm
        sent_back.move_element(index, wanted_z)
        state = sent_back.state
        assert state.elements[index].z == pytest.approx(wanted_z), (index, by_mm)
        assert state.image_z >= state.last_back_z() + 1.0 - 1e-6
        refocus(sent_back)


def test_a_typed_gap_of_a_return_pass_is_not_refused_for_the_image_plane():
    """Closing the gap in front of the lens met twice brings its second meeting nearer to the
    image plane, which stays as far from where the two passes part."""
    model = OpticalModel(empty=True)
    model.append_element(model.make_paraxial_lens(-200.0))
    model.insert_element(model.make_paraxial_lens(150.0, 160.0))
    model.insert_element(model.make_mirror(260.0, incidence_deg=0.0))
    model.send_light_back(2, 1)
    model.focus_is_locked = True
    model.state.image_z = model.state.last_back_z() + 5.0
    model.set_gap(0, 20.0)
    lens, met_twice = model.state.elements[:2]
    assert met_twice.z - lens.back_z == pytest.approx(20.0)
    assert model.state.image_z >= model.state.last_back_z() + 1.0 - 1e-6
