"""A beam round across itself (#208): ``BeamField.round_across_beam``, against hand values."""

import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core import OpticalModel
from raycrafter.core.beam_profile import ray_weights
from raycrafter.core.image_simulation import _lighting
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.project_file import project_from_dict, project_to_dict
from raycrafter.core.ray_launch import (
    AXIS_START_Z,
    beam_at_first_lens,
    launch_beam,
    launch_rays,
)
from raycrafter.core.state import BeamField, state_from_dict, state_to_dict
from raycrafter.core.zmx_left_out import left_out_of_zmx
from tests.act508 import act508_bench, act508_model

DIAMETER_MM = 6.0
ANGLE_DEG = 40.0
OFFSET_MM = 1.5


def source_plane_crossings(model: OpticalModel, beam: BeamField, pupil_x, pupil_y):
    """Where each ray of ``beam`` crosses the source plane (x, y in mm), as launched."""
    state = model.state
    rays = launch_rays(state, beam, build_optic(state), pupil_x, pupil_y)
    distance_mm = state.beam_reference_z() - AXIS_START_Z
    x = np.asarray(rays.x + distance_mm * rays.L / rays.N, dtype=float)
    y = np.asarray(rays.y + distance_mm * rays.M / rays.N, dtype=float)
    return x, y, rays


def edge_points():
    """Pupil points at the four ends of the x and y diameters."""
    return np.array([1.0, -1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0, -1.0])


def test_a_beam_round_across_itself_is_stretched_in_y_by_one_over_cosine_of_its_angle():
    model = act508_model()
    beam = BeamField(
        diameter_mm=DIAMETER_MM, angle_deg=ANGLE_DEG, offset_mm=OFFSET_MM, round_across_beam=True
    )
    x, y, _ = source_plane_crossings(model, beam, *edge_points())
    assert x == pytest.approx([DIAMETER_MM / 2, -DIAMETER_MM / 2, 0.0, 0.0])  # x: the diameter
    half_y = DIAMETER_MM / 2 / math.cos(math.radians(ANGLE_DEG))
    assert y == pytest.approx([OFFSET_MM, OFFSET_MM, OFFSET_MM + half_y, OFFSET_MM - half_y])
    assert half_y == pytest.approx(3.9162, abs=1e-4)  # 3 / cos 40 degrees, by hand


def test_the_rays_of_such_a_beam_are_a_circle_at_right_angles_to_it():
    """Seen along the beam, the rays' ends are DIAMETER_MM / 2 from the centre all round."""
    model = act508_model()
    beam = BeamField(diameter_mm=DIAMETER_MM, angle_deg=ANGLE_DEG, round_across_beam=True)
    angle = np.linspace(0.0, 2.0 * np.pi, 13)[:-1]
    x, y, rays = source_plane_crossings(model, beam, np.cos(angle), np.sin(angle))
    direction = np.array(
        [0.0, math.sin(math.radians(ANGLE_DEG)), math.cos(math.radians(ANGLE_DEG))]
    )
    points = np.column_stack([x, y, np.zeros_like(x)])
    across = points - np.outer(points @ direction, direction)
    assert np.linalg.norm(across, axis=1) == pytest.approx(DIAMETER_MM / 2)


def test_a_beam_not_round_across_itself_is_launched_as_before():
    model = act508_model()
    beam = BeamField(diameter_mm=DIAMETER_MM, angle_deg=ANGLE_DEG, offset_mm=OFFSET_MM)
    assert beam.round_across_beam is False
    x, y, _ = source_plane_crossings(model, beam, *edge_points())
    assert x == pytest.approx([3.0, -3.0, 0.0, 0.0])
    assert y == pytest.approx([OFFSET_MM, OFFSET_MM, OFFSET_MM + 3.0, OFFSET_MM - 3.0])


def test_the_stretch_is_nothing_on_the_axis_and_the_same_for_either_sign_of_angle():
    model = act508_model()
    for angle_deg in (0.0, -ANGLE_DEG):
        beam = BeamField(diameter_mm=DIAMETER_MM, angle_deg=angle_deg, round_across_beam=True)
        _, y, _ = source_plane_crossings(model, beam, *edge_points())
        half_y = DIAMETER_MM / 2 / math.cos(math.radians(angle_deg))
        assert y[2:] == pytest.approx([half_y, -half_y])


def test_a_converging_round_beam_still_aims_every_ray_at_one_point():
    model = act508_model()
    beam = BeamField(
        diameter_mm=DIAMETER_MM, angle_deg=ANGLE_DEG, vergence_dioptres=10.0, round_across_beam=True
    )
    pupil_x, pupil_y = np.linspace(-1.0, 1.0, 9), np.linspace(1.0, -1.0, 9)
    state = model.state
    rays = launch_beam(state, beam, build_optic(state), pupil_x, pupil_y)
    # 100 mm beyond the source plane (V = 10 D), every ray is at one height.
    distance_mm = state.beam_reference_z() - AXIS_START_Z + 100.0
    y_there = np.asarray(rays.y + distance_mm * rays.M / rays.N, dtype=float)
    x_there = np.asarray(rays.x + distance_mm * rays.L / rays.N, dtype=float)
    assert y_there == pytest.approx(y_there[0])
    assert x_there == pytest.approx(0.0, abs=1e-9)


def test_a_beam_copy_keeps_the_setting():
    beam = BeamField(round_across_beam=True)
    assert replace(beam, angle_x_deg=1.0).round_across_beam is True
    assert beam_at_first_lens(act508_model().state, beam).round_across_beam is True


def test_the_stop_and_the_scan_mirror_set_the_beams_so_the_setting_does_nothing():
    plain = BeamField(diameter_mm=DIAMETER_MM, angle_deg=ANGLE_DEG)
    round_beam = BeamField(diameter_mm=DIAMETER_MM, angle_deg=ANGLE_DEG, round_across_beam=True)
    model = act508_model()
    model.set_stop(0)
    model.set_fields_fill_stop(True)
    pupil = edge_points()
    assert source_plane_crossings(model, plain, *pupil)[1] == pytest.approx(
        source_plane_crossings(model, round_beam, *pupil)[1]
    )
    mirrored = act508_model()
    mirrored.set_scan_mirror(True)
    assert source_plane_crossings(mirrored, plain, *pupil)[1] == pytest.approx(
        source_plane_crossings(mirrored, round_beam, *pupil)[1]
    )


def test_a_gaussian_round_across_the_beam_has_its_weights_by_distance_across_the_beam():
    model = act508_model()
    model.set_beam_profile("gaussian")
    beam = BeamField(diameter_mm=DIAMETER_MM, angle_deg=ANGLE_DEG, round_across_beam=True)
    pupil_x, pupil_y = np.array([0.0, 1.0, 0.0, 0.6]), np.array([0.0, 0.0, 1.0, 0.8])
    weights = ray_weights(model.state, beam, pupil_x, pupil_y)
    assert weights == pytest.approx([1.0, math.exp(-2.0), math.exp(-2.0), math.exp(-2.0)])
    # The side and top edges are as bright: both are 3 mm from the centre across the beam,
    # though the top one is 3.9 mm up in the source plane.
    x, y, _ = source_plane_crossings(model, beam, pupil_x[1:3], pupil_y[1:3])
    assert abs(y[1]) == pytest.approx(3.9162, abs=1e-4) and abs(x[0]) == pytest.approx(3.0)


def test_the_setting_is_saved_and_old_files_load_without_it(tmp_path):
    model = act508_model()
    model.set_field_value(0, "round_across_beam", True)
    assert model.state.fields[0].round_across_beam is True
    assert state_from_dict(state_to_dict(model.state)) == model.state
    assert project_from_dict(project_to_dict(model.state)).fields[0].round_across_beam is True

    data = project_to_dict(model.state)
    data["format_version"] = 22
    del data["fields"][0]["round_across_beam"]
    assert project_from_dict(data).fields[0].round_across_beam is False


def test_the_scripting_interface_sets_and_reports_it():
    bench = act508_bench()
    assert bench.fields[0].round_across_beam is False
    assert bench.set_field(0, round_across_beam=True).round_across_beam is True
    assert bench.add_field().round_across_beam is True  # a copy of the selected field
    assert bench.set_field(1, round_across_beam=False).round_across_beam is False
    bench.set_finite_object()
    assert bench.fields[0].round_across_beam is None
    with pytest.raises(ValueError, match="round_across_beam"):
        bench.set_field(0, round_across_beam=True)


def test_the_agent_tools_set_and_report_it():
    tools = DesignTools(act508_model())
    design = tools.set_field(0, round_across_beam=True)
    assert design["fields"][0]["round_across_beam"] is True
    assert tools.get_design()["fields"][0]["round_across_beam"] is True


def test_save_zmx_says_a_tilted_round_beam_is_left_out_unless_it_has_no_effect():
    model = act508_model()
    model.set_field_value(0, "round_across_beam", True)
    assert left_out_of_zmx(model.state) == []  # on the axis, it makes no difference
    model.set_field_value(0, "angle_deg", 5.0)
    (item,) = left_out_of_zmx(model.state)
    assert "round across itself" in item
    model.set_stop(0)
    model.set_fields_fill_stop(True)
    assert left_out_of_zmx(model.state) == []


def test_a_scene_is_imaged_with_light_that_is_not_round_across_the_beam():
    model = act508_model()
    model.set_field_value(0, "round_across_beam", True)
    lit, _ = _lighting(model.state)
    assert lit.fields[0].round_across_beam is False
