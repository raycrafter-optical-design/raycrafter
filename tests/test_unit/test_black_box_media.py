"""A black box has air on both sides, or it is refused (#270).

A box's surrogate was fitted in air, so a box beside an immersion medium stopped every trace
("must have air on both sides") and the window silently stopped updating. Each way of getting
there is refused with a reason, and changes nothing.
"""

from __future__ import annotations

import pytest

from raycrafter.core.materials import WATER
from raycrafter.core.model import OpticalModel
from raycrafter.core.project_file import ProjectFileError, project_from_dict, project_to_dict
from raycrafter.core.state import BeamField
from tests.act508 import act508_model

PART = "Thorlabs LSM54-850"
NEEDS_AIR = "needs air on both sides"


def model_with_water_gap() -> OpticalModel:
    """A lens with water behind it, an 850 nm beam, and room for a box in that water."""
    model = act508_model()
    model.state.fields = [BeamField(diameter_mm=4.0, wavelength_nm=850.0)]
    model.set_gap_medium(0, WATER)
    return model


def model_with_box() -> OpticalModel:
    """A box at 30 mm, then a lens, each in air."""
    model = act508_model()
    model.state.fields = [BeamField(diameter_mm=4.0, wavelength_nm=850.0)]
    model.state.elements.clear()
    model.insert_elements([model.make_lens(PART, front_z=30.0)])
    model.insert_elements([model.make_lens("AC254-050-A", front_z=200.0)])
    return model


def test_a_box_cannot_be_placed_in_a_gap_filled_with_water():
    model = model_with_water_gap()
    count = len(model.state.elements)
    box = model.make_lens(PART, front_z=model.state.elements[0].back_z + 20.0)
    with pytest.raises(ValueError, match=NEEDS_AIR):
        model.insert_elements([box])
    assert len(model.state.elements) == count
    assert box.medium_after == "air"  # the caller's part is untouched


def test_a_box_cannot_be_appended_behind_a_lens_with_water_behind_it():
    model = model_with_water_gap()
    count = len(model.state.elements)
    with pytest.raises(ValueError, match=NEEDS_AIR):
        model.add_lens(PART)
    assert len(model.state.elements) == count


def test_the_gap_beside_a_box_cannot_be_filled():
    model = model_with_box()
    box_index = next(index for index, lens in enumerate(model.state.elements) if lens.is_black_box)
    for gap_index in (box_index, box_index - 1):
        with pytest.raises(ValueError, match=NEEDS_AIR):
            model.set_gap_medium(gap_index, WATER)
    assert {element.medium_after for element in model.state.elements} == {"air"}
    model.set_gap_medium(box_index + 1, WATER)  # a gap away from the box is fine


def test_a_box_cannot_be_moved_into_a_filled_gap():
    model = model_with_box()
    lens_index = 1
    model.set_gap_medium(lens_index, WATER)  # behind the lens, so the box is not beside it
    state = model.state
    before = [(element.part_number, element.z, element.medium_after) for element in state.elements]
    with pytest.raises(ValueError, match=NEEDS_AIR):
        model.move_to(0, state.elements[1].back_z + 20.0)  # the box past the lens
    assert [(e.part_number, e.z, e.medium_after) for e in state.elements] == before
    # The drag does not swap either: the box is held in front of the lens
    assert model.move_element(0, state.elements[1].back_z + 20.0) is None
    assert state.elements[0].is_black_box


def test_a_project_with_a_box_in_water_is_refused_whole_or_as_a_named_design():
    model = model_with_box()
    data = project_to_dict(model.state)
    box_data = next(item for item in data["elements"] if item["type"] == "black_box")
    data["elements"][data["elements"].index(box_data)]["medium_after"] = WATER
    with pytest.raises(ProjectFileError, match=NEEDS_AIR):
        project_from_dict(data)

    data = project_to_dict(model.state)
    data["source_medium"] = WATER  # the gap in front of a first box
    with pytest.raises(ProjectFileError, match=NEEDS_AIR):
        project_from_dict(data)


def test_a_lens_cannot_be_replaced_by_a_box_in_a_filled_gap():
    from raycrafter.core.replacement import replace_lens

    model = model_with_water_gap()
    state = model.state
    before = state.elements[0].part_number
    with pytest.raises(ValueError, match=NEEDS_AIR):
        replace_lens(state, 0, model.make_lens(PART, front_z=50.0))
    assert state.elements[0].part_number == before


def test_a_named_design_with_a_box_in_water_is_refused():
    from raycrafter.core.named_designs import add_design

    model = model_with_box()
    designs = []
    add_design(designs, model.state, "variant")
    data = project_to_dict(model.state, designs)
    design = data["named_designs"][0]["design"]
    for item in design["elements"]:
        item["medium_after"] = WATER
    with pytest.raises(ProjectFileError, match=f"named design 'variant'.*{NEEDS_AIR}"):
        project_from_dict(data)


def model_with_water_then_lens_then_box() -> OpticalModel:
    """Two lenses with water between them, then a box in air behind the second lens."""
    model = act508_model()
    model.state.fields = [BeamField(diameter_mm=4.0, wavelength_nm=850.0)]
    model.state.elements.clear()
    model.insert_elements([model.make_lens("AC254-050-A", front_z=30.0)])
    model.insert_elements([model.make_lens("AC254-050-A", front_z=80.0)])
    model.insert_elements([model.make_lens(PART, front_z=150.0)])
    model.set_gap_medium(0, WATER)  # between the two lenses
    return model


def test_deleting_the_lens_between_water_and_a_box_is_refused():
    """The gap in front of a deleted element takes the place of both its gaps, with its medium:
    the water would then be in front of the box."""
    model = model_with_water_then_lens_then_box()
    state = model.state
    before = [(element.part_number, element.z, element.medium_after) for element in state.elements]
    with pytest.raises(ValueError, match=NEEDS_AIR):
        model.delete_element(1)
    assert [(e.part_number, e.z, e.medium_after) for e in state.elements] == before
    model.delete_element(2)  # the box itself may go
    model.delete_element(1)  # and then the lens


def test_an_iris_between_water_and_a_box_is_held_rather_than_moved_away():
    """A set iris separates the water in front of it from the air round the box behind; moving it
    elsewhere would leave the box beside the water, so it stays (the drag does not raise)."""
    model = model_with_water_then_lens_then_box()
    iris = model.make_aperture(model.state.elements[1].back_z + 10.0, 10.0)
    model.insert_elements([iris])
    model.set_gap_medium(1, WATER)  # lens 2 to the iris; the iris to the box stays air
    state = model.state
    assert [element.medium_after for element in state.elements] == [WATER, WATER, "air", "air"]
    before = [(element.name, element.z, element.medium_after) for element in state.elements]
    assert model.move_element(2, 10.0) is None  # in front of the first lens
    assert [(e.name, e.z, e.medium_after) for e in state.elements] == before


def test_a_box_cannot_be_carried_past_an_iris_with_water_behind_it():
    """A set iris parts the air in front of it from the water behind; the media stay with their
    gaps, so a box dragged past it would have the water in front of it (found by fuzzing the
    moves: not only a swap with a lens does this)."""
    from raycrafter.core import moving

    model = act508_model()
    model.state.fields = [BeamField(diameter_mm=4.0, wavelength_nm=850.0)]
    model.state.elements.clear()
    model.insert_elements([model.make_lens(PART, front_z=30.0)])
    model.insert_elements([model.make_aperture(120.0, 10.0)])
    model.insert_elements([model.make_lens("AC254-050-A", front_z=250.0)])
    model.set_gap_medium(1, WATER)  # from the iris to the lens
    state = model.state
    before = [(element.name, element.z, element.medium_after) for element in state.elements]
    wanted_z = 150.0  # behind the iris

    assert NEEDS_AIR in moving.box_move_refusal(state, 0, wanted_z)
    assert model.move_element(0, wanted_z) is None
    assert [(e.name, e.z, e.medium_after) for e in state.elements] == before
    with pytest.raises(ValueError, match=NEEDS_AIR):
        model.move_to(0, wanted_z)
    assert [(e.name, e.z, e.medium_after) for e in state.elements] == before
