"""The underfilled scan mirror (#208): a laser narrower than the face, against hand geometry."""

import math

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import OpticalModel
from raycrafter.core.beam_profile import mirror_power_shares, ray_weights
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.project_file import ProjectFileError, project_from_dict, project_to_dict
from raycrafter.core.ray_launch import AXIS_START_Z, launch_rays
from raycrafter.core.scan_mirror import mirror_rays
from raycrafter.core.state import BeamField, state_from_dict, state_to_dict

LASER_MM = 4.0
EDGE_POINTS = (np.array([1.0, -1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0, -1.0]))


def underfilled_model(**settings) -> OpticalModel:
    model = OpticalModel()
    settings = {"minor_diameter_mm": 50.0, "laser_diameter_mm": LASER_MM, **settings}
    model.set_scan_mirror(True, underfilled=True, **settings)
    return model


def test_at_rest_the_beam_is_the_laser_round():
    model = underfilled_model()
    rays = mirror_rays(model.state, *EDGE_POINTS, 0.0)
    assert rays.x == pytest.approx([2.0, -2.0, 0.0, 0.0])
    assert rays.y == pytest.approx([0.0, 0.0, 2.0, -2.0])
    assert rays.slope_x == pytest.approx(0.0) and rays.slope_y == pytest.approx(0.0)
    assert rays.hits_face.all()


@pytest.mark.parametrize("angle_deg", [-20.0, 8.0, 25.0])
def test_at_an_angle_it_is_round_across_itself_as_a_beam_that_is_round_across_itself(angle_deg):
    """With a face too big to clip and no thickness, the rays are those of stage 1's beam."""
    model = underfilled_model()
    pupil_x = np.cos(np.linspace(0.0, 2.0 * np.pi, 9)[:-1])
    pupil_y = np.sin(np.linspace(0.0, 2.0 * np.pi, 9)[:-1])
    mirror = mirror_rays(model.state, pupil_x, pupil_y, angle_deg)
    # D in x, and D / cos(angle) in y where the beam crosses a plane normal to the axis (the
    # source plane): the extreme y over the pupil.
    assert np.ptp(mirror.x) == pytest.approx(LASER_MM)
    assert np.ptp(mirror.y) == pytest.approx(LASER_MM / math.cos(math.radians(angle_deg)))

    plain = OpticalModel()
    beam = BeamField(diameter_mm=LASER_MM, angle_deg=angle_deg, round_across_beam=True)
    state = plain.state
    rays = launch_rays(state, beam, build_optic(state), pupil_x, pupil_y)
    distance_mm = state.beam_reference_z() - AXIS_START_Z
    beam_x = np.asarray(rays.x + distance_mm * rays.L / rays.N)
    beam_y = np.asarray(rays.y + distance_mm * rays.M / rays.N)
    assert mirror.x == pytest.approx(beam_x)
    assert np.sort(mirror.y) == pytest.approx(np.sort(beam_y))
    assert mirror.slope_y == pytest.approx(math.tan(math.radians(angle_deg)))


@pytest.mark.parametrize("angle_deg", [-20.0, 0.0, 12.0])
def test_the_beams_centre_leaves_where_the_turned_mirror_meets_the_lasers_axis(angle_deg):
    thickness_mm = 10.0
    model = underfilled_model(thickness_mm=thickness_mm)
    centre = np.zeros(1)
    rays = mirror_rays(model.state, centre, centre, angle_deg)
    # By hand: the face makes 45 - angle / 2 degrees with the plane across the axis, its middle
    # is half the thickness out from the axis of rotation, along its normal.
    tilt = math.radians(45.0 - angle_deg / 2.0)
    normal = np.array([0.0, -math.sin(tilt), math.cos(tilt)])
    rest_normal = np.array([0.0, -math.sin(math.radians(45.0)), math.cos(math.radians(45.0))])
    middle = thickness_mm / 2.0 * (normal - rest_normal)
    # The laser's axis is x = 0, z = 0 (it travels in y): it meets the face at this y.
    expected_y = middle[1] - middle[2] / math.tan(tilt)
    assert rays.face_x[0] == pytest.approx(0.0)
    assert rays.face_z[0] == pytest.approx(model.state.source_z)
    assert rays.face_y[0] == pytest.approx(expected_y)
    if angle_deg == 0.0:  # at rest the face's middle is the axis's point
        assert expected_y == pytest.approx(0.0)
    # The point is on the face.
    assert (np.array([0.0, rays.face_y[0], 0.0]) - middle) @ normal == pytest.approx(0.0, abs=1e-12)


def test_the_face_clips_a_laser_wider_than_it_is_seen():
    """The face is 10 mm across seen along the beam at rest: round, radius 5 mm."""
    model = underfilled_model(minor_diameter_mm=10.0, laser_diameter_mm=14.0)
    pupil_x = np.array([0.0, 0.2, 0.0, 0.5, 0.6, 1.0])
    pupil_y = np.array([0.0, 0.0, 0.6, 0.5, 0.6, 0.0])
    # Radii across the beam: 0, 1.4, 4.2, 4.95 (inside), 5.94, 7 (outside).
    hits = mirror_rays(model.state, pupil_x, pupil_y, 0.0).hits_face
    assert list(hits) == [True, True, True, True, False, False]

    state = model.state
    beam = state.fields[state.selected_field_index]
    rays = launch_rays(state, beam, build_optic(state), pupil_x, pupil_y)
    assert list(np.asarray(rays.i) > 0) == [True, True, True, True, False, False]


def test_a_narrow_laser_is_never_clipped_at_rest_and_the_overfilled_mirror_never_blocks():
    assert mirror_rays(underfilled_model().state, *EDGE_POINTS, 0.0).hits_face.all()
    overfilled = OpticalModel()
    overfilled.set_scan_mirror(True)
    assert mirror_rays(overfilled.state, *EDGE_POINTS, 0.0).hits_face.all()


def test_a_wide_laser_is_clipped_where_the_face_looks_narrower_along_the_scan():
    """The face seen along the beam is 10 mm across and 10 sqrt(2) cos(45 + angle / 2) mm along
    the scan: half of that is 5.79, 5.0 and 4.05 mm at -20, 0 and +20 degrees. A laser 9 mm
    wide reaches 4.5 mm out along the scan: it fits at the first two angles, not the third."""
    model = underfilled_model(minor_diameter_mm=10.0, laser_diameter_mm=9.0)
    top = np.array([1.0])
    fits = [
        bool(mirror_rays(model.state, np.zeros(1), top, angle_deg).hits_face[0])
        for angle_deg in (-20.0, 0.0, 20.0)
    ]
    assert fits == [True, True, False]


def test_a_converging_laser_still_aims_all_its_rays_at_one_point_after_the_mirror():
    model = underfilled_model()
    pupil_x, pupil_y = np.linspace(-1.0, 1.0, 7), np.linspace(1.0, -1.0, 7)
    rays = mirror_rays(model.state, pupil_x, pupil_y, 0.0, vergence_per_mm=0.01)  # 10 D
    at_100_mm = np.column_stack([rays.x + 100.0 * rays.slope_x, rays.y + 100.0 * rays.slope_y])
    assert at_100_mm == pytest.approx(0.0, abs=1e-9)


def test_the_scan_beams_have_the_lasers_diameter_and_are_round_across_themselves():
    model = underfilled_model(laser_diameter_mm=3.0, minor_diameter_mm=10.0)
    assert {beam.diameter_mm for beam in model.state.fields} == {3.0}
    assert all(beam.round_across_beam for beam in model.state.fields)
    model.set_scan_mirror(laser_diameter_mm=5.0)
    assert {beam.diameter_mm for beam in model.state.fields} == {5.0}
    model.set_scan_mirror(underfilled=False)
    assert {beam.diameter_mm for beam in model.state.fields} == {10.0}
    assert not any(beam.round_across_beam for beam in model.state.fields)
    with pytest.raises(ValueError, match="diameter"):  # still set by the scan
        model.set_field_value(0, "diameter_mm", 2.0)


def test_the_laser_sets_the_gaussian_edge_and_the_power_the_face_takes():
    model = underfilled_model(minor_diameter_mm=10.0, laser_diameter_mm=14.0)
    pupil_x, pupil_y = np.array([0.0, 1.0]), np.array([0.0, 0.0])
    weights = ray_weights(model.state, model.state.fields[0], pupil_x, pupil_y)
    assert weights == pytest.approx([1.0, math.exp(-2.0)])  # the laser's edge, not the face's
    (share,) = mirror_power_shares(model.state, np.array([0.0]))
    assert 0.3 < share < 1.0  # the face (r = 5) takes only part of the laser (r = 7)
    narrow = underfilled_model(minor_diameter_mm=50.0)
    assert mirror_power_shares(narrow.state, np.array([0.0, 10.0])) == pytest.approx([1.0, 1.0])


def test_the_settings_are_saved_and_older_files_open_overfilled():
    model = underfilled_model(laser_diameter_mm=3.5)
    assert state_from_dict(state_to_dict(model.state)) == model.state
    loaded = project_from_dict(project_to_dict(model.state))
    assert loaded.scan_mirror == model.state.scan_mirror and loaded.scan_mirror.underfilled
    assert loaded.fields == model.state.fields

    data = project_to_dict(OpticalModel().state)
    data["format_version"] = 22
    for key in ("underfilled", "laser_diameter_mm"):
        del data["scan_mirror"][key]
    assert not project_from_dict(data).scan_mirror.underfilled

    data = project_to_dict(model.state)
    data["scan_mirror"]["laser_diameter_mm"] = 0.0
    with pytest.raises(ProjectFileError, match="laser diameter"):
        project_from_dict(data)


def test_a_laser_diameter_out_of_range_is_refused_and_nothing_changes():
    model = underfilled_model()
    before = model.state.scan_mirror
    with pytest.raises(ValueError, match="laser diameter"):
        model.set_scan_mirror(laser_diameter_mm=0.0)
    assert model.state.scan_mirror == before


def test_the_scripting_interface_and_the_agent_tools_set_and_report_it():
    bench = Bench()
    bench.set_scan_mirror(True, underfilled=True, laser_diameter_mm=3.0)
    assert bench.scan_mirror.underfilled and bench.scan_mirror.laser_diameter_mm == 3.0
    assert {field.diameter_mm for field in bench.fields} == {3.0}

    tools = DesignTools(OpticalModel())
    design = tools.set_scan_mirror(True, underfilled=True, laser_diameter_mm=2.5)
    assert design["scan_mirror"]["underfilled"] is True
    assert design["scan_mirror"]["laser_diameter_mm"] == 2.5
