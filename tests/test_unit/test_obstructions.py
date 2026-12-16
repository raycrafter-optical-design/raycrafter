"""Obstructions with spider vanes (#374): their geometry, their place on the bench and files.

The analyses of an obstructed pupil are checked in ``test_obstruction_analyses``.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from raycrafter.core import OpticalModel, obstructions
from raycrafter.core.materials import WATER
from raycrafter.core.optic_builder import ObstructionAperture, build_optic
from raycrafter.core.project_file import ProjectFileError, project_from_dict, project_to_dict
from raycrafter.core.state import (
    PlacedLens,
    PlacedObstruction,
    state_from_dict,
    state_to_dict,
)
from raycrafter.core.user_parts import load_part, part_from_elements, save_part
from tests.act508 import act508_model


def model_with(**settings) -> OpticalModel:
    """The ACT508-200-A at z = 100 mm with an obstruction at z = 50 mm."""
    model = act508_model()
    model.insert_element(model.make_obstruction(50.0, **settings))
    return model


# ----------------------------------------------------------------------------- geometry


def test_a_round_body_blocks_inside_its_circle_only():
    disc = obstructions.make_obstruction(0.0, diameter_mm=4.0, vane_count=0)
    x = np.array([0.0, 1.99, 2.01, 0.0, 1.5])
    y = np.array([0.0, 0.0, 0.0, -1.99, 1.5])
    assert obstructions.blocked(disc, x, y).tolist() == [True, True, False, True, False]


def test_an_ellipse_and_a_rectangle_off_the_axis():
    ellipse = obstructions.make_obstruction(
        0.0, shape="ellipse", width_mm=6.0, height_mm=2.0, centre_y_mm=5.0, vane_count=0
    )
    x, y = np.array([2.9, 0.0, 0.0]), np.array([5.0, 5.9, 3.9])
    assert obstructions.blocked(ellipse, x, y).tolist() == [True, True, False]
    rectangle = obstructions.make_obstruction(
        0.0, shape="rectangle", width_mm=6.0, height_mm=2.0, centre_x_mm=-1.0, vane_count=0
    )
    x, y = np.array([-3.9, 1.9, 2.1]), np.array([0.9, -0.9, 0.0])
    assert obstructions.blocked(rectangle, x, y).tolist() == [True, True, False]


def test_vanes_run_outwards_from_the_centre_at_their_angles():
    spider = obstructions.make_obstruction(
        0.0, diameter_mm=0.0, vane_count=3, vane_width_mm=0.2, vane_angle_deg=90.0
    )
    assert obstructions.vane_angles_deg(spider).tolist() == pytest.approx([90.0, 210.0, 330.0])
    # Up the first vane, but not down: a vane starts at the centre.
    x, y = np.array([0.05, 0.05]), np.array([20.0, -20.0])
    assert obstructions.blocked(spider, x, y).tolist() == [True, False]
    angle = math.radians(210.0)
    on_second = (10.0 * math.cos(angle), 10.0 * math.sin(angle))
    assert obstructions.blocked(spider, np.array([on_second[0]]), np.array([on_second[1]]))[0]


def test_the_default_is_a_small_disc_with_four_vanes_of_one_mm_in_an_x():
    obstruction = obstructions.make_obstruction(0.0)
    assert obstruction.vane_count == 4 and obstruction.vane_width_mm == 1.0
    assert obstruction.vane_angle_deg == 45.0
    assert obstruction.shape == "round" and obstruction.diameter_mm > 0.0


def test_one_that_blocks_nothing_has_no_surface():
    assert obstructions.make_obstruction(0.0, diameter_mm=0.0, vane_count=0).surface_count == 0
    nothing = obstructions.make_obstruction(0.0, diameter_mm=0.0, vane_width_mm=0.0)
    assert nothing.surface_count == 0
    assert obstructions.make_obstruction(0.0, diameter_mm=0.0).surface_count == 1  # vanes alone


def test_its_surface_blocks_what_its_geometry_says():
    model = model_with(diameter_mm=6.0, vane_count=4, vane_width_mm=1.0)
    optic = build_optic(model.state)
    aperture = optic.surfaces.surfaces[1].aperture
    assert isinstance(aperture, ObstructionAperture)
    x = np.linspace(-10.0, 10.0, 41)
    x, y = np.meshgrid(x, x)
    obstruction = model.state.elements[0]
    assert np.array_equal(aperture.contains(x, y), ~obstructions.blocked(obstruction, x, y))


def test_outlines_for_drawing():
    obstruction = obstructions.make_obstruction(0.0, diameter_mm=4.0, centre_x_mm=1.0)
    x, y = obstructions.body_outline_mm(obstruction)
    assert np.hypot(x - 1.0, y) == pytest.approx(2.0)
    vanes = obstructions.vane_outlines_mm(obstruction, reach_mm=10.0)
    assert len(vanes) == 4
    for vane_x, vane_y in vanes:  # each reaches the circle it is drawn to, and no further
        assert np.hypot(vane_x, vane_y).max() == pytest.approx(10.0, abs=0.6)


# -------------------------------------------------------------------------------- rules


@pytest.mark.parametrize(
    "settings",
    [
        {"diameter_mm": -1.0},
        {"width_mm": float("nan")},
        {"vane_count": 13},
        {"vane_count": 2.5},
        {"vane_width_mm": -0.1},
        {"centre_x_mm": 1e4},
        {"vane_angle_deg": float("inf")},
        {"shape": "star"},
        {"radius_mm": 3.0},
    ],
)
def test_bad_settings_are_refused_and_change_nothing(settings):
    model = model_with()
    before = model.state.elements[0]
    kept = PlacedObstruction(**{**before.__dict__})
    with pytest.raises(ValueError):
        model.set_obstruction(0, **settings)
    assert model.state.elements[0] == kept


def test_set_obstruction_changes_it_and_needs_an_obstruction():
    model = model_with()
    model.set_obstruction(0, shape="rectangle", width_mm=8.0, height_mm=5.0, vane_angle_deg=-90.0)
    obstruction = model.state.elements[0]
    assert obstruction.shape == "rectangle" and obstruction.vane_angle_deg == 270.0
    assert obstruction.usual_name == "Obstruction 8 × 5 mm"
    with pytest.raises(ValueError, match="not an obstruction"):
        model.set_obstruction(1, diameter_mm=3.0)


def test_an_obstruction_takes_neither_role():
    model = model_with()
    with pytest.raises(ValueError, match="stop"):
        model.set_stop(0)
    with pytest.raises(ValueError, match="back aperture"):
        model.set_back_aperture(0)


def test_it_goes_into_a_locked_gap_and_out_again():
    model = act508_model()
    model.add_lens("ACT508-200-A")
    state = model.state
    state.elements[1].z = state.elements[0].back_z + 80.0
    state.image_z = state.elements[1].back_z + 200.0
    model.make_assembly(0, 1, "pair")
    middle = state.elements[0].back_z + 40.0
    lens_z = [lens.z for lens in state.lenses]
    model.insert_elements([model.make_obstruction(middle)])
    assert [type(element) for element in state.elements] == [
        PlacedLens,
        PlacedObstruction,
        PlacedLens,
    ]
    assert state.elements[0].locked_to_next and state.elements[1].locked_to_next
    model.move_element(1, middle + 10.0)
    assert state.elements[1].z == pytest.approx(middle + 10.0)
    model.delete_element(1)
    assert [lens.z for lens in state.lenses] == lens_z


def test_turning_an_assembly_round_mirrors_it_in_x():
    model = act508_model()
    state = model.state
    z = state.elements[0].back_z + 20.0
    shadow = model.make_obstruction(z, centre_x_mm=2.0, centre_y_mm=1.0, vane_angle_deg=30.0)
    model.insert_elements([shadow])
    model.add_lens("ACT508-200-A")
    model.make_assembly(0, 2, "turned")
    model.flip_assembly(0)
    obstruction = next(e for e in state.elements if isinstance(e, PlacedObstruction))
    assert (obstruction.centre_x_mm, obstruction.centre_y_mm) == (-2.0, 1.0)
    assert obstruction.vane_angle_deg == pytest.approx(150.0)


def test_the_gaps_either_side_hold_one_medium():
    model = model_with()
    model.set_gap_medium(0, WATER)  # behind the obstruction
    assert model.state.source_medium == WATER and model.state.elements[0].medium_after == WATER


# -------------------------------------------------------------------------------- files


def test_state_and_project_round_trip():
    state = model_with(
        shape="ellipse",
        width_mm=7.0,
        height_mm=5.0,
        centre_y_mm=-1.5,
        vane_count=3,
        vane_width_mm=0.5,
        vane_angle_deg=12.0,
        label="Secondary",
    ).state
    assert state_from_dict(json.loads(json.dumps(state_to_dict(state)))) == state
    assert project_from_dict(json.loads(json.dumps(project_to_dict(state)))) == state


def test_a_bad_obstruction_in_a_project_file_is_refused():
    data = project_to_dict(model_with().state)
    data["elements"][0]["vane_count"] = -1
    with pytest.raises(ProjectFileError, match="vanes"):
        project_from_dict(data)
    data = project_to_dict(model_with().state)
    data["elements"][0]["is_stop"] = True
    with pytest.raises(ProjectFileError, match="obstruction"):
        project_from_dict(data)


def test_a_user_part_keeps_its_obstruction(tmp_path):
    part = part_from_elements("shadow", model_with(centre_x_mm=1.0, label="O").state.elements)
    loaded = load_part(save_part(part, tmp_path))
    assert loaded.elements == part.elements
