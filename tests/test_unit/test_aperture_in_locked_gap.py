"""An aperture has no thickness, so it may stand in a locked gap or inside an assembly."""

import pytest

from raycrafter.core.model import OpticalModel
from raycrafter.core.project_file import load_project, save_project
from raycrafter.core.state import PlacedAperture


@pytest.fixture
def afocal() -> OpticalModel:
    """Paraxial lenses of f = 100 mm (z = 100) and 50 mm (z = 250), the gap between locked:
    a beam focuses at z = 200."""
    model = OpticalModel()
    model.delete_element(0)
    model.insert_element(model.make_paraxial_lens(100.0, 100.0))
    model.insert_element(model.make_paraxial_lens(50.0, 250.0))
    model.state.image_z = 400.0
    model.set_gap_locked(0, True)
    return model


def place_iris(model: OpticalModel, requested_z: float) -> int:
    """As the aperture tool does: at the free position nearest the request."""
    front_z = model.free_front_z(0.0, requested_z, first_lens_offset_mm=None)
    assert front_z is not None
    return model.insert_element(model.make_aperture(front_z, 3.0))


def positions(model: OpticalModel) -> list[float]:
    return [element.z for element in model.state.elements]


def locks(model: OpticalModel) -> list[bool]:
    return [gap.locked for gap in model.air_gaps()]


def test_an_aperture_goes_into_a_locked_gap_and_nothing_else_moves(afocal):
    assert place_iris(afocal, 200.0) == 1
    assert positions(afocal) == [100.0, 200.0, 250.0]
    assert afocal.state.image_z == 400.0
    assert locks(afocal) == [True, True, False]
    assert afocal.block_indices(0) == [0, 1, 2]


@pytest.mark.parametrize("paraxial", [True, False])
def test_a_lens_still_cannot_go_into_a_locked_gap(afocal, paraxial):
    lens = (
        afocal.make_paraxial_lens(80.0, 200.0)
        if paraxial
        else afocal.make_lens("AC254-050-A", 180.0)
    )
    front_z = afocal.free_front_z(lens.thickness, 200.0)
    assert not 100.0 < front_z < 250.0
    with pytest.raises(ValueError, match="locked"):
        afocal.insert_element(lens)
    assert positions(afocal) == [100.0, 250.0]


def test_an_aperture_joins_the_assembly_it_goes_into(afocal):
    assembly = afocal.make_assembly(0, 1, "Relay")
    index = place_iris(afocal, 200.0)
    assert [element.assembly_id for element in afocal.state.elements] == [assembly] * 3
    assert afocal.assembly_name(index) == "Relay"
    afocal.flip_assembly(0)  # the whole run turns round, aperture and all
    assert positions(afocal) == pytest.approx([100.0, 150.0, 250.0])


def test_dragging_a_held_aperture_moves_only_it(afocal):
    index = place_iris(afocal, 200.0)
    assert afocal.move_element(index, 180.0) is None
    assert positions(afocal) == [100.0, 180.0, 250.0]
    assert locks(afocal) == [True, True, False]


@pytest.mark.parametrize("outside_z, order", [(40.0, [1, 0, 2]), (330.0, [0, 2, 1])])
def test_a_held_aperture_drags_out_and_the_gap_closes_up_locked(afocal, outside_z, order):
    index = place_iris(afocal, 200.0)
    assert afocal.move_element(index, outside_z) == order
    iris_index = order.index(1)
    assert afocal.state.elements[iris_index].z == outside_z
    assert [lens.z for lens in afocal.state.lenses] == [100.0, 250.0]  # no lens moved
    assert afocal.block_indices(iris_index) == [iris_index]  # free of the others
    afocal.delete_element(iris_index)
    assert locks(afocal) == [True, False]  # the lenses are locked as before


@pytest.mark.parametrize("start_z", [60.0, 330.0])
def test_a_loose_aperture_drags_into_a_locked_gap_and_out_again(afocal, start_z):
    index = afocal.insert_element(afocal.make_aperture(start_z, 3.0))
    new_order = afocal.move_element(index, 210.0)
    assert new_order is not None
    assert positions(afocal) == [100.0, 210.0, 250.0]
    assert locks(afocal) == [True, True, False]

    afocal.move_element(1, start_z)
    assert sorted(positions(afocal)) == sorted([100.0, 250.0, start_z])
    assert [lens.z for lens in afocal.state.lenses] == [100.0, 250.0]
    iris_index = positions(afocal).index(start_z)
    afocal.delete_element(iris_index)
    assert locks(afocal) == [True, False]  # as it was before the aperture came


def test_an_aperture_dragged_through_an_assembly_joins_it_and_leaves_it_whole(afocal):
    afocal.make_assembly(0, 1, "Relay")
    index = afocal.insert_element(afocal.make_aperture(60.0, 3.0))
    names = []
    for requested_z in (180.0, 220.0, 320.0, 150.0, 40.0):
        order = afocal.move_element(index, requested_z)
        index = index if order is None else order.index(index)
        names.append(afocal.assembly_name(index))
        assert [lens.z for lens in afocal.state.lenses] == [100.0, 250.0]
        assert afocal.state.elements[index].z == requested_z
    assert names == ["Relay", "Relay", None, "Relay", None]
    assert [element.assembly_id is None for element in afocal.state.elements] == [
        True,
        False,
        False,
    ]
    assert afocal.air_gaps()[1].in_assembly


def test_a_stop_stays_the_stop_as_it_is_dragged_in_and_out(afocal):
    index = afocal.insert_element(afocal.make_aperture(60.0, 3.0))
    afocal.set_stop(index)
    order = afocal.move_element(index, 200.0)
    assert afocal.state.elements[order.index(index)].is_stop


def test_dragging_a_lens_still_moves_the_whole_group(afocal):
    place_iris(afocal, 200.0)
    afocal.move_element(2, 270.0)
    assert positions(afocal) == pytest.approx([120.0, 220.0, 270.0])


def test_deleting_a_held_aperture_leaves_the_lenses_locked(afocal):
    place_iris(afocal, 200.0)
    afocal.delete_element(1)
    assert positions(afocal) == [100.0, 250.0]
    assert locks(afocal) == [True, False]


def test_deleting_a_held_aperture_leaves_the_assembly_whole(afocal):
    afocal.make_assembly(0, 1, "Relay")
    place_iris(afocal, 200.0)
    afocal.delete_element(1)
    assert afocal.assembly_name(0) == afocal.assembly_name(1) == "Relay"
    assert afocal.air_gaps()[0].in_assembly and afocal.air_gaps()[0].locked


def test_an_assembly_of_one_lens_and_an_aperture_dissolves_without_the_aperture(afocal):
    afocal.set_gap_locked(0, False)
    index = afocal.insert_element(afocal.make_aperture(270.0, 3.0))
    afocal.make_assembly(1, index)
    afocal.delete_element(index)
    assert afocal.state.assembly_names == {}
    assert [element.assembly_id for element in afocal.state.elements] == [None, None]
    assert locks(afocal) == [False, False]


def test_an_aperture_at_the_end_of_a_locked_group_still_moves_with_it(afocal):
    afocal.set_gap_locked(0, False)
    index = afocal.insert_element(afocal.make_aperture(270.0, 3.0))
    afocal.set_gap_locked(1, True)  # locked to the lens in front only
    afocal.move_element(index, 290.0)
    assert positions(afocal) == pytest.approx([100.0, 270.0, 290.0])
    afocal.delete_element(index)
    assert locks(afocal) == [False, False]


def test_an_aperture_goes_into_a_locked_image_gap_without_moving_the_image(afocal):
    afocal.set_gap_locked(1, True)
    index = place_iris(afocal, 300.0)
    assert index == 2 and afocal.state.image_z == 400.0
    assert locks(afocal) == [True, True, True]
    afocal.move_element(index, 900.0)  # it stops in front of the image plane
    assert afocal.state.elements[index].z < 400.0
    assert afocal.state.image_z == 400.0
    afocal.delete_element(index)
    assert locks(afocal) == [True, True] and afocal.state.image_gap_locked


def test_an_aperture_added_without_a_position_fits_a_locked_image_gap(afocal):
    afocal.set_gap_locked(1, True)
    afocal.state.image_z = 252.0  # closer than the usual spacing of a new element
    afocal.add_aperture(3.0)
    assert 250.0 <= afocal.state.elements[-1].z < 252.0
    assert afocal.state.image_z == 252.0 and locks(afocal) == [True, True, True]


def test_an_aperture_cannot_go_behind_a_locked_image_plane(afocal):
    afocal.set_gap_locked(1, True)
    with pytest.raises(ValueError, match="in front of it"):
        afocal.insert_element(afocal.make_aperture(450.0))
    assert afocal.free_front_z(0.0, 450.0, first_lens_offset_mm=None) < 400.0


def test_a_stop_at_the_intermediate_focus_of_a_fixed_relay_can_be_filled(afocal):
    """What the rule is for: the lens spacing stays fixed and the stop goes between."""
    afocal.state.fields[0].angle_deg = 1.0
    index = place_iris(afocal, 150.0)
    afocal.move_element(index, 180.0)
    afocal.set_stop(index)
    afocal.set_fields_fill_stop(True)
    assert afocal.trace_fast().spot.has_light
    assert positions(afocal) == [100.0, 180.0, 250.0]


def test_a_plossl_pair_holding_an_aperture_says_why_it_cannot_be_replaced():
    model = OpticalModel()
    model.delete_element(0)
    model.insert_element(model.make_lens("AC254-050-A", 100.0))
    model.make_plossl(0)
    left, right = model.state.elements
    model.insert_element(model.make_aperture(0.5 * (left.back_z + right.z), 3.0))
    assert model.in_plossl_pair(0)
    with pytest.raises(ValueError, match="holds an aperture"):
        model.replace_plossl_pair(0, "AC254-075-A")
    model.delete_element(1)
    model.replace_plossl_pair(0, "AC254-075-A")
    assert model.in_plossl_pair(0)


def test_an_aperture_inside_an_assembly_is_saved_and_undone(afocal, tmp_path):
    afocal.make_assembly(0, 1, "Relay")
    afocal.clear_undo_history()
    place_iris(afocal, 200.0)
    afocal.record_undo_step()
    save_project(afocal.state, tmp_path / "relay.raycrafter")
    assert load_project(tmp_path / "relay.raycrafter").elements == afocal.state.elements
    afocal.undo()
    assert positions(afocal) == [100.0, 250.0]


def test_an_aperture_that_cannot_be_put_back_is_left_where_it_was():
    model = OpticalModel()
    model.set_finite_object(True)  # nothing may stand in front of the object plane
    index = model.insert_element(model.make_aperture(150.0, 3.0))
    model.set_gap_locked(0, True)
    before = [(element.z, element.locked_to_next) for element in model.state.elements]
    model.move_element(index, -500.0)  # in front of the start of the axis and the object
    after = [(element.z, element.locked_to_next) for element in model.state.elements]
    assert len(after) == 2 and any(isinstance(e, PlacedAperture) for e in model.state.elements)
    assert after == before or model.state.elements[0].z >= model.state.source_z
