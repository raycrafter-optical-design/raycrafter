"""The end of a light guide as the design's light (#330): the points it makes, the rules that
keep them its own, its file, and the light it sends through an objective."""

import json
import math

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import fields
from raycrafter.core.beam_profile import is_gaussian, ray_weights, set_beam_profile
from raycrafter.core.collection import compute_collection
from raycrafter.core.light_guide import emission_weights, fields_match_guide, set_light_guide
from raycrafter.core.model import OpticalModel
from raycrafter.core.project_file import ProjectFileError, project_from_dict, project_to_dict
from raycrafter.core.project_upgrades import UPGRADES
from raycrafter.core.state import BeamProfile, LightGuide, ObjectPoint
from raycrafter.core.zmx_export import writes_gaussian_apodization
from raycrafter.core.zmx_left_out import left_out_of_zmx
from tests.act508 import act508_model
from tests.test_unit.test_collection import BACK_APERTURE_RADIUS_MM, FOCAL_LENGTH_MM, relay


def guide_model(diameter_mm: float = 0.4, numerical_aperture: float = 0.22) -> OpticalModel:
    model = act508_model()
    model.set_light_guide(diameter_mm, numerical_aperture)
    return model


def test_a_guide_makes_object_points_at_its_centre_and_rim_with_gaussian_light():
    model = act508_model()  # beams on the first lens
    model.set_light_guide(0.4, 0.22)
    state = model.state
    assert state.light_guide == LightGuide(0.4, 0.22)
    assert [light.height_y_mm for light in state.fields] == [0.0, 0.2, -0.2]
    assert all(isinstance(light, ObjectPoint) for light in state.fields)
    assert {light.numerical_aperture for light in state.fields} == {0.22}
    assert state.source_z < state.first_surface_z()  # an object in front of the lens
    assert state.beam_profile == BeamProfile.GAUSSIAN and is_gaussian(state)


def test_its_points_have_every_wavelength_and_change_wavelength_together():
    model = guide_model()
    model.set_field_wavelengths([500.0, 600.0])
    state = model.state
    assert [(light.height_y_mm, light.wavelength_nm) for light in state.fields] == [
        (0.0, 500.0),
        (0.0, 600.0),
        (0.2, 500.0),
        (0.2, 600.0),
        (-0.2, 500.0),
        (-0.2, 600.0),
    ]
    model.set_field_value(3, "wavelength_nm", 650.0)
    assert [light.wavelength_nm for light in state.fields] == [500.0, 650.0] * 3
    assert fields_match_guide(state)


def test_the_guide_sets_its_points_and_their_number():
    model = guide_model()
    for attribute in ("numerical_aperture", "height_y_mm", "height_x_mm"):
        with pytest.raises(ValueError, match="light guide sets"):
            model.set_field_value(0, attribute, 0.3)
    with pytest.raises(ValueError, match="light guide makes"):
        model.add_field()
    with pytest.raises(ValueError, match="light guide makes"):
        model.remove_fields([1])
    assert len(model.state.fields) == 3


def test_changing_it_moves_its_points_and_a_refused_change_changes_nothing():
    model = guide_model()
    model.set_light_guide(diameter_mm=2.0)
    assert [light.height_y_mm for light in model.state.fields] == [0.0, 1.0, -1.0]
    assert model.state.light_guide == LightGuide(2.0, 0.22)  # the NA is kept
    before = json.dumps(project_to_dict(model.state))
    for bad in ({"numerical_aperture": 1.2}, {"diameter_mm": 0.0}, {"numerical_aperture": 0.0}):
        with pytest.raises(ValueError):
            model.set_light_guide(**bad)
        assert json.dumps(project_to_dict(model.state)) == before


def test_switching_it_off_keeps_its_centre_points_and_beams_take_it_away():
    """Rob, 261209: the default design's three wavelengths became nine fields, which were left
    behind; now only the centre point at each wavelength stays."""
    model = guide_model()
    model.set_field_wavelengths([500.0, 600.0])
    model.select_field(3)  # the rim above at 600 nm
    model.clear_light_guide()
    state = model.state
    assert state.light_guide is None
    assert [(light.height_y_mm, light.wavelength_nm) for light in state.fields] == [
        (0.0, 500.0),
        (0.0, 600.0),
    ]
    assert state.selected_field_index == 1  # the centre, at the same wavelength
    model.add_field()  # they are the user's own now
    model.set_light_guide()
    assert model.state.light_guide == LightGuide()  # a new guide: nothing is remembered
    model.set_finite_object(False)
    assert model.state.light_guide is None and not model.state.has_finite_object


def test_its_points_are_gaussian_across_the_pupil_other_object_points_uniform():
    model = guide_model()
    x, y = np.array([0.0, 1.0, 0.6]), np.array([0.0, 0.0, 0.8])
    point = model.state.fields[1]
    assert ray_weights(model.state, point, x, y) == pytest.approx([1.0, *[math.exp(-2.0)] * 2])
    model.set_gaussian_fill_factor(2.0)
    assert ray_weights(model.state, point, x, y)[1] == pytest.approx(math.exp(-0.5))
    model.set_beam_profile("uniform")
    assert ray_weights(model.state, point, x, y) == pytest.approx([1.0] * 3)
    model.set_beam_profile("gaussian")
    model.clear_light_guide()
    assert not is_gaussian(model.state)
    assert ray_weights(model.state, point, x, y) == pytest.approx([1.0] * 3)


def test_a_project_keeps_the_guide_and_refuses_points_that_are_not_its_own():
    model = guide_model(1.0, 0.39)
    data = json.loads(json.dumps(project_to_dict(model.state)))
    assert data["light_guide"] == {"diameter_mm": 1.0, "numerical_aperture": 0.39}
    loaded = project_from_dict(data)
    assert loaded.light_guide == LightGuide(1.0, 0.39) and loaded.fields == model.state.fields
    data["fields"][1]["height_y_mm"] = 0.3
    with pytest.raises(ProjectFileError, match="not the points it makes"):
        project_from_dict(data)
    upgraded = UPGRADES[32]({"elements": []})
    assert upgraded["light_guide"] is None


def test_the_emission_is_even_or_gaussian_in_the_direction_sine_and_cut_at_the_na():
    model = guide_model(0.4, 0.3)
    edge = math.asin(0.3)
    angles_deg = np.degrees([0.0, edge / 2, edge, edge * 1.01])
    gaussian = emission_weights(model.state, angles_deg, 555.0)
    sine = np.sin(np.radians(angles_deg)) / 0.3
    expected = np.cos(np.radians(angles_deg)) * np.exp(-2.0 * sine**2)
    assert gaussian[:3] == pytest.approx(expected[:3]) and gaussian[3] == 0.0
    model.set_beam_profile("uniform")
    uniform = emission_weights(model.state, angles_deg, 555.0)
    assert uniform[:3] == pytest.approx(np.cos(np.radians(angles_deg[:3])))


@pytest.mark.parametrize("profile", ["uniform", "gaussian"])
def test_the_light_an_objective_collects_from_a_guide(profile):
    """The 4f relay's objective takes in tan(theta) up to 10 / 50 from every point of the core
    (its back aperture is on its back focal plane), about the axis, as the guide sends its
    light. Of the guide's light, even in the direction sine, it collects (sin a / NA)^2;
    Gaussian, (1 - exp(-2 q)) / (1 - exp(-2)) with q that ratio."""
    state = relay()
    set_light_guide(state, diameter_mm=1.0, numerical_aperture=0.3)
    set_beam_profile(state, profile)
    result = compute_collection(state)
    accepted = math.atan(BACK_APERTURE_RADIUS_MM / FOCAL_LENGTH_MM)
    ratio = (math.sin(accepted) / 0.3) ** 2
    expected = ratio if profile == "uniform" else (1 - math.exp(-2 * ratio)) / (1 - math.exp(-2))
    assert result.collected_of_all == pytest.approx(expected, abs=0.01)
    assert result.delivered == pytest.approx(1.0, abs=1e-6)  # the tube lens is wide enough
    assert result.object_radius_mm == pytest.approx(0.5)
    assert "light guide's core" in result.notes[0]


def test_a_guide_that_fits_in_the_objective_is_collected_whole():
    state = relay()
    set_light_guide(state, diameter_mm=1.0, numerical_aperture=0.1)  # inside tan = 0.2
    assert compute_collection(state).collected_of_all == pytest.approx(1.0)


def test_set_light_guide_in_a_state_with_no_lens():
    state = act508_model().state
    state.elements = []
    set_light_guide(state, 0.2, 0.22)
    assert len(state.fields) == 3 * len({light.wavelength_nm for light in state.fields})


def test_a_script_and_an_agent_set_the_guide():
    bench = Bench()
    bench.add_lens("ACT508-200-A")
    bench.set_light_guide(diameter_mm=0.4, numerical_aperture=0.39)
    assert bench.light_guide == LightGuide(0.4, 0.39)
    assert bench._call("get_design")["light_guide"] == {
        "diameter_mm": 0.4,
        "numerical_aperture": 0.39,
    }
    assert fields.source_to_lens_mm(bench._state()) > 0.0
    bench.set_light_guide(False)
    assert bench.light_guide is None and bench._call("get_design")["light_guide"] is None


def test_a_zmx_file_says_it_leaves_the_guide_out_but_keeps_its_gaussian():
    model = guide_model()
    assert "the light guide (its points are written as object fields)" in left_out_of_zmx(
        model.state
    )
    assert writes_gaussian_apodization(model.state)  # the pupil is the cone's edge
