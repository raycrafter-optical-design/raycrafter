"""A beam tilted in x as well as y (#210): ``BeamField.angle_x_deg`` and ``offset_x_mm``."""

import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import OpticalModel
from raycrafter.core.fields import (
    chief_ray_angle_deg,
    set_finite_object,
    swung_to_angle,
    tilted_across,
)
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.project_file import project_from_dict, project_to_dict
from raycrafter.core.ray_launch import AXIS_START_Z, launch_beam, launch_rays
from raycrafter.core.scan_mirror import fields_match_mirror, set_scan_mirror
from raycrafter.core.state import BeamField, ObjectPoint, state_from_dict, state_to_dict
from raycrafter.core.zmx_left_out import left_out_of_zmx

ANGLE_X_DEG = -4.0
ANGLE_Y_DEG = 9.0
DIAMETER_MM = 6.0


def tilted() -> BeamField:
    return BeamField(
        diameter_mm=DIAMETER_MM,
        angle_deg=ANGLE_Y_DEG,
        angle_x_deg=ANGLE_X_DEG,
        offset_mm=1.5,
        offset_x_mm=-0.75,
    )


def crossings(beam: BeamField, pupil_x, pupil_y):
    """Where each ray crosses the source plane, and the rays as launched."""
    model = OpticalModel()
    state = model.state
    rays = launch_beam(state, beam, build_optic(state), pupil_x, pupil_y)
    distance_mm = state.beam_reference_z() - AXIS_START_Z
    x = np.asarray(rays.x + distance_mm * rays.L / rays.N, dtype=float)
    y = np.asarray(rays.y + distance_mm * rays.M / rays.N, dtype=float)
    return x, y, rays


def test_the_slopes_of_a_beam_are_the_tangents_of_its_two_angles():
    _, _, rays = crossings(tilted(), np.zeros(1), np.zeros(1))
    assert float(rays.L[0] / rays.N[0]) == pytest.approx(math.tan(math.radians(ANGLE_X_DEG)))
    assert float(rays.M[0] / rays.N[0]) == pytest.approx(math.tan(math.radians(ANGLE_Y_DEG)))


def test_the_beam_centre_is_where_its_two_offsets_put_it():
    x, y, _ = crossings(tilted(), np.zeros(1), np.zeros(1))
    assert (x[0], y[0]) == pytest.approx((-0.75, 1.5))


def test_a_beam_with_no_x_tilt_is_launched_as_before():
    plain = BeamField(diameter_mm=DIAMETER_MM, angle_deg=ANGLE_Y_DEG, offset_mm=1.5)
    assert (plain.angle_x_deg, plain.offset_x_mm) == (0.0, 0.0)
    pupil_x, pupil_y = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    x, y, rays = crossings(plain, pupil_x, pupil_y)
    assert x == pytest.approx([0.0, 3.0, 0.0])
    assert y == pytest.approx([1.5, 1.5, 4.5])
    assert np.asarray(rays.L) == pytest.approx(0.0)


@pytest.mark.parametrize("round_across", [False, True])
def test_a_tilt_in_x_and_y_makes_the_source_plane_section_an_ellipse(round_across):
    """Round across itself, a beam's rays are a circle seen along it: so on the plane they are
    an ellipse stretched by 1 / cos(angle to the axis) along the tilt's projection."""
    beam = replace(tilted(), round_across_beam=round_across, offset_mm=0.0, offset_x_mm=0.0)
    angles = np.linspace(0.0, 2.0 * np.pi, 3601)[:-1]
    x, y, _ = crossings(beam, np.cos(angles), np.sin(angles))
    slope = np.array(
        [math.tan(math.radians(ANGLE_X_DEG)), math.tan(math.radians(ANGLE_Y_DEG)), 1.0]
    )
    direction = slope / np.linalg.norm(slope)
    points = np.column_stack([x, y, np.zeros_like(x)])
    across = points - np.outer(points @ direction, direction)
    radius = DIAMETER_MM / 2
    if round_across:
        assert np.linalg.norm(across, axis=1) == pytest.approx(radius)
        stretch = 1.0 / direction[2]
        along = slope[:2] / np.hypot(*slope[:2])
        extent = np.abs(points[:, :2] @ along).max()
        assert extent == pytest.approx(radius * stretch)
    else:
        assert np.hypot(x, y) == pytest.approx(radius)  # round in the source plane


def test_a_converging_beam_tilted_in_x_still_aims_at_one_point():
    beam = replace(tilted(), round_across_beam=True, vergence_dioptres=10.0)  # a point 100 mm on
    angles = np.linspace(0.0, 2.0 * np.pi, 9)[:-1]
    model = OpticalModel()
    state = model.state
    rays = launch_rays(state, beam, build_optic(state), np.cos(angles), np.sin(angles))
    distance_mm = state.beam_reference_z() - AXIS_START_Z + 100.0
    there_x = np.asarray(rays.x + distance_mm * rays.L / rays.N, dtype=float)
    there_y = np.asarray(rays.y + distance_mm * rays.M / rays.N, dtype=float)
    assert there_x == pytest.approx(there_x[0])
    assert there_y == pytest.approx(there_y[0])


def test_the_angle_to_the_axis_is_that_of_the_direction():
    beam = tilted()
    slope = math.hypot(math.tan(math.radians(ANGLE_X_DEG)), math.tan(math.radians(ANGLE_Y_DEG)))
    assert beam.angle_to_axis_deg == pytest.approx(math.degrees(math.atan(slope)))
    assert BeamField(angle_deg=-3.0).angle_to_axis_deg == pytest.approx(3.0)


def test_the_chief_ray_angle_is_signed_by_the_tilt_in_y_and_unchanged_without_x():
    state = OpticalModel().state
    assert chief_ray_angle_deg(state, BeamField(angle_deg=-3.0)) == -3.0
    assert chief_ray_angle_deg(state, tilted()) == pytest.approx(tilted().angle_to_axis_deg)
    assert chief_ray_angle_deg(state, replace(tilted(), angle_deg=-9.0)) == pytest.approx(
        -tilted().angle_to_axis_deg
    )
    assert chief_ray_angle_deg(state, BeamField(angle_x_deg=-2.0)) == pytest.approx(-2.0)


def test_swinging_a_beam_that_leans_in_x_keeps_the_way_it_leans():
    state = OpticalModel().state
    swung = swung_to_angle(state, tilted(), 5.0)
    assert chief_ray_angle_deg(state, swung) == pytest.approx(5.0)
    original = np.array([math.tan(math.radians(ANGLE_X_DEG)), math.tan(math.radians(ANGLE_Y_DEG))])
    new = np.array(
        [math.tan(math.radians(swung.angle_x_deg)), math.tan(math.radians(swung.angle_deg))]
    )
    assert new / np.linalg.norm(new) == pytest.approx(original / np.linalg.norm(original))
    assert swung.offset_mm == tilted().offset_mm  # it keeps its offset, as ever
    # With no x tilt it is only the y angle that changes, as before.
    assert swung_to_angle(state, BeamField(angle_deg=1.0), 5.0).angle_x_deg == 0.0


def test_a_step_across_the_lean_is_in_x_for_a_beam_that_leans_in_y():
    step = tilted_across(BeamField(angle_deg=4.0), 0.5)
    assert step.angle_deg == 4.0
    assert step.angle_x_deg == pytest.approx(0.5, abs=1e-4)
    leaning = tilted()
    across = tilted_across(leaning, 0.5)
    first = np.array(
        [math.tan(math.radians(leaning.angle_x_deg)), math.tan(math.radians(leaning.angle_deg))]
    )
    second = np.array(
        [math.tan(math.radians(across.angle_x_deg)), math.tan(math.radians(across.angle_deg))]
    )
    assert (second - first) @ first == pytest.approx(0.0, abs=1e-12)  # at right angles
    assert np.linalg.norm(second - first) == pytest.approx(math.tan(math.radians(0.5)))


def test_a_beam_tilted_in_x_lands_where_the_lens_sends_it_with_or_without_aiming():
    """A lens of f = 100 mm puts the chief ray at f tan(angle) in x and y, aimed or not."""
    from raycrafter.core.analysis import trace_spot

    model = OpticalModel()
    model.add_lens("AC254-100-A")
    model.autofocus()
    beam = BeamField(diameter_mm=4.0, angle_deg=3.0, angle_x_deg=-5.0)
    landing = {}
    for fills_stop in (False, True):
        model.state.fields = [beam]
        if fills_stop:
            model.set_stop(0)
            model.set_fields_fill_stop(True)
            assert model.state.fields_fill_stop
        spot = trace_spot(model.state, beam)
        weight = spot.weight / spot.weight.sum()
        landing[fills_stop] = (np.sum(weight * spot.position_x), np.sum(weight * spot.position_y))
    # The image of a distant point is at f tan(angle) in each direction: the landing point is
    # in proportion to the slopes (f tan(angle) is a little off for a real lens).
    ratio = math.tan(math.radians(-5.0)) / math.tan(math.radians(3.0))
    for x, y in landing.values():
        assert x / y == pytest.approx(ratio, rel=0.03)
    assert landing[True] == pytest.approx(landing[False], rel=0.05)  # aimed: the pivot moves


# ------------------------------------------------------------------------------------- files


def test_the_tilt_and_offset_in_x_survive_the_project_file():
    state = OpticalModel().state
    state.fields = [tilted()]
    loaded = project_from_dict(project_to_dict(state))
    assert loaded.fields[0] == tilted()
    assert state_from_dict(state_to_dict(state)).fields[0] == tilted()


def test_a_version_23_project_loads_with_no_tilt_in_x():
    data = project_to_dict(OpticalModel().state)
    data["format_version"] = 23
    for field_data in data["fields"]:
        del field_data["angle_x_deg"], field_data["offset_x_mm"]
    loaded = project_from_dict(data)
    assert (loaded.fields[0].angle_x_deg, loaded.fields[0].offset_x_mm) == (0.0, 0.0)


def test_a_zmx_file_keeps_the_fields_angles_in_x_and_y(tmp_path):
    model = OpticalModel()
    model.add_lens("AC254-100-A")
    model.state.fields = [
        BeamField(angle_deg=0.0),
        BeamField(angle_deg=3.0, angle_x_deg=1.5),
        BeamField(angle_deg=2.0),
    ]
    path = tmp_path / "tilted.zmx"
    model.save_zmx(str(path))
    xfln = [line for line in path.read_text(encoding="utf-8").splitlines() if "XFLN" in line]
    assert any(float(word) == pytest.approx(1.5) for word in xfln[0].split()[1:])
    model.load_zmx(str(path))
    pairs = {(light.angle_deg, light.angle_x_deg) for light in model.state.fields}
    assert pairs == {(0.0, 0.0), (2.0, 0.0), (3.0, 1.5)}


def test_a_design_with_x_offsets_says_a_zmx_file_leaves_them_out():
    state = OpticalModel().state
    state.fields = [tilted(), BeamField()]
    assert any("offsets" in item for item in left_out_of_zmx(state))


# ---------------------------------------------------------------------------- the scan mirror


def test_a_scan_mirror_is_not_matched_by_beams_that_lean_in_x():
    model = OpticalModel()
    set_scan_mirror(model.state, enabled=True)
    assert fields_match_mirror(model.state)
    model.state.fields[0] = replace(model.state.fields[0], angle_x_deg=1.0)
    assert not fields_match_mirror(model.state)


def test_the_scan_mirror_makes_beams_without_x_tilts():
    model = OpticalModel()
    model.state.fields = [tilted()]
    set_scan_mirror(model.state, enabled=True)
    assert all(
        light.angle_x_deg == 0.0 and light.offset_x_mm == 0.0 for light in model.state.fields
    )


# ------------------------------------------------------------------------ scripting and fields


def test_set_field_sets_the_x_tilt_and_reports_it():
    bench = Bench()
    info = bench.set_field(0, angle_deg=2.0, angle_x_deg=-1.0, offset_x_mm=0.5)
    assert (info.angle_deg, info.angle_x_deg, info.offset_x_mm) == (2.0, -1.0, 0.5)
    assert bench.fields[0].offset_mm == 0.0


def test_an_x_angle_of_90_degrees_is_refused():
    bench = Bench()
    with pytest.raises(ValueError, match="not possible"):
        bench.set_field(0, angle_x_deg=90.0)


def test_a_beam_becomes_an_object_point_off_the_axis_in_x_too():
    model = OpticalModel()
    model.add_lens("AC254-100-A")
    model.state.fields = [replace(BeamField(), angle_deg=2.0, angle_x_deg=-3.0)]
    set_finite_object(model.state, True)
    (point,) = model.state.fields
    assert isinstance(point, ObjectPoint)
    distance_mm = model.state.first_lens_z() - model.state.source_z
    assert point.height_x_mm == pytest.approx(distance_mm * math.tan(math.radians(3.0)))
    assert point.height_y_mm == pytest.approx(-distance_mm * math.tan(math.radians(2.0)))
