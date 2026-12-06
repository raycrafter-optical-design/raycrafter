"""The overfilled scan mirror at the source plane (#79), against reflection worked out afresh."""

import math

import numpy as np
import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core import OpticalModel
from raycrafter.core.analysis import transmitted_beam_diameter
from raycrafter.core.field_sweep import compute_back_aperture
from raycrafter.core.image_simulation import _lighting
from raycrafter.core.overlays import compute_annotations
from raycrafter.core.plot_geometry import axis_ranges, scan_mirror_outlines
from raycrafter.core.project_file import ProjectFileError, project_from_dict, project_to_dict
from raycrafter.core.ray_launch import pupil_points
from raycrafter.core.scan_mirror import mirror_rays, scan_angles_deg
from raycrafter.core.state import (
    AXIS_START_Z,
    BeamField,
    ScanMirror,
    state_from_dict,
    state_to_dict,
)
from raycrafter.core.vignetting import compute_vignetting

LENS_Z = 150.0
SOURCE_Z = 50.0
REST = math.radians(45.0)
ROOT_2 = math.sqrt(2.0)


def model_with_mirror(**settings) -> OpticalModel:
    """An ideal lens, with the source plane 100 mm in front of it and a mirror on it."""
    model = OpticalModel(add_default_lens=False)
    model.insert_element(model.make_paraxial_lens(100.0, LENS_Z, 50.0))
    model.state.source_gap_locked = False
    model.state.source_z = SOURCE_Z
    model.state.image_z = LENS_Z + 100.0
    model.set_scan_mirror(True, **settings)
    return model


def mirror_plane(angle_deg: float, thickness_mm: float):
    """The face of the mirror in (x, y, z from the source plane) for a beam at ``angle_deg``:
    its middle and its normal. Worked out from where the axis of rotation is."""
    axis_point = -thickness_mm / 2.0 * np.array([0.0, -math.sin(REST), math.cos(REST)])
    # Turned by half the beam's angle, so that the laser (travelling in +y) leaves at it.
    tilt = REST - math.radians(angle_deg) / 2.0
    normal = np.array([0.0, -math.sin(tilt), math.cos(tilt)])
    return axis_point + thickness_mm / 2.0 * normal, normal


def reflected(direction, normal):
    """A direction after reflection in a plane with this normal."""
    return direction - 2.0 * (direction @ normal) * normal


def traced_from_face(model, angle_deg, pupil_x, pupil_y, vergence_per_mm=0.0):
    """The rays' points on the face (z from the source plane) and unit directions."""
    rays = mirror_rays(model.state, pupil_x, pupil_y, angle_deg, vergence_per_mm)
    points = np.column_stack([rays.face_x, rays.face_y, rays.face_z - SOURCE_Z])
    directions = np.column_stack([rays.slope_x, rays.slope_y, np.ones_like(rays.slope_x)])
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    # The line through the crossing of the source plane goes through the point on the face.
    on_line = np.column_stack(
        [rays.x + rays.slope_x * points[:, 2], rays.y + rays.slope_y * points[:, 2]]
    )
    assert on_line == pytest.approx(points[:, :2], abs=1e-12)
    return points, directions


# ------------------------------------------------------------------------------- geometry


@pytest.mark.parametrize("thickness_mm", [0.0, 1.5])
@pytest.mark.parametrize("angle_deg", [-20.0, 0.0, 7.0, 25.0])
def test_the_rays_leave_the_outline_of_the_turned_mirror(thickness_mm, angle_deg):
    model = model_with_mirror(minor_diameter_mm=6.0, thickness_mm=thickness_mm)
    around = np.linspace(0.0, 2.0 * np.pi, 13)
    points, directions = traced_from_face(model, angle_deg, np.cos(around), np.sin(around))

    middle, normal = mirror_plane(angle_deg, thickness_mm)
    from_middle = points - middle
    assert from_middle @ normal == pytest.approx(0.0, abs=1e-12)  # on the face
    along = np.cross(normal, [1.0, 0.0, 0.0])
    rim = (from_middle[:, 0] / 3.0) ** 2 + (from_middle @ along / (3.0 * ROOT_2)) ** 2
    assert rim == pytest.approx(1.0)  # on its elliptical rim
    laser = np.array([0.0, 1.0, 0.0])
    expected = np.tile(reflected(laser, normal), (around.size, 1))
    assert directions == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("vergence_dioptres", [-3.0, 4.0])
def test_a_laser_beam_with_vergence_stays_put_as_the_mirror_turns(vergence_dioptres):
    thickness_mm = 1.0
    model = model_with_mirror(thickness_mm=thickness_mm)
    pupil_x, pupil_y = pupil_points("hexapolar", 2)
    # Where the laser aims: the mirror image, at rest, of the point 1/V along the axis.
    middle, normal = mirror_plane(0.0, thickness_mm)
    point = np.array([0.0, 0.0, 1000.0 / vergence_dioptres])
    aim = point - 2.0 * ((point - middle) @ normal) * normal

    for angle_deg in (-15.0, 0.0, 10.0):
        points, directions = traced_from_face(
            model, angle_deg, pupil_x, pupil_y, vergence_dioptres / 1000.0
        )
        _middle, turned = mirror_plane(angle_deg, thickness_mm)
        for start, direction in zip(points, directions):
            incoming = reflected(direction, turned)  # back to the laser's side
            miss = np.cross(aim - start, incoming)
            assert np.linalg.norm(miss) == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize(
    ("angle_deg", "change_percent"), [(-10.0, 8.3), (-5.0, 4.3), (5.0, -4.5), (10.0, -9.1)]
)
def test_the_mirrors_outline_sets_the_width_along_the_scan(angle_deg, change_percent):
    model = model_with_mirror(minor_diameter_mm=10.0)
    pupil_x = np.array([0.0, 0.0, -1.0, 1.0])
    pupil_y = np.array([-1.0, 1.0, 0.0, 0.0])
    points, directions = traced_from_face(model, angle_deg, pupil_x, pupil_y)
    across = points - np.outer(points @ directions[0], directions[0])
    along_mm = np.linalg.norm(across[1] - across[0])
    assert along_mm == pytest.approx(10.0 * ROOT_2 * math.cos(math.radians(45 + angle_deg / 2)))
    assert 100.0 * (along_mm / 10.0 - 1.0) == pytest.approx(change_percent, abs=0.05)
    assert np.linalg.norm(across[3] - across[2]) == pytest.approx(10.0)  # out of the side view


def test_at_rest_the_beam_is_that_of_the_field_with_no_mirror():
    model = model_with_mirror()
    spot = model.trace_fast().spots[1]  # the beam at 0 degrees
    model.set_scan_mirror(False)
    np.testing.assert_allclose(model.trace_fast().spots[1].position_y, spot.position_y, atol=1e-12)


@pytest.mark.parametrize("angle_deg", [-8.0, 8.0])
def test_thickness_moves_the_middle_of_the_face_along_it(angle_deg):
    model = model_with_mirror(thickness_mm=2.0)
    points, _directions = traced_from_face(model, angle_deg, np.zeros(1), np.zeros(1))
    middle, _normal = mirror_plane(angle_deg, 2.0)
    assert points[0] == pytest.approx(middle, abs=1e-12)
    assert np.sign(points[0, 1]) == np.sign(angle_deg)


@pytest.mark.parametrize("angle_deg", [3.0, 6.0])
def test_the_beams_on_the_back_aperture_of_an_ideal_relay(angle_deg):
    scan_mm, tube_mm = 50.0, 200.0
    model = OpticalModel(add_default_lens=False)
    for focal_length_mm, z in ((scan_mm, 100.0), (tube_mm, 350.0)):
        model.insert_element(model.make_paraxial_lens(focal_length_mm, z, 50.8))
    pupil_z = 350.0 + tube_mm
    model.insert_element(model.make_aperture(pupil_z))
    model.set_back_aperture(2)
    model.state.source_gap_locked = False
    model.state.source_z = 100.0 - scan_mm
    model.state.image_z = pupil_z + 10.0
    model.set_scan_mirror(True, minor_diameter_mm=3.0)

    result = compute_back_aperture(model.state, max_angle_deg=angle_deg, points=3)
    assert result.max_walk_mm == pytest.approx(0.0, abs=1e-9)
    angles = np.radians([-angle_deg, 0.0, angle_deg])
    # Across itself the beam is the mirror's outline; the plane cuts it obliquely.
    footprint_mm = 3.0 * ROOT_2 * np.cos(REST + angles / 2.0) / np.cos(angles)
    heights = [np.ptp(each.rim_y) for each in result.scan_footprints]
    assert heights == pytest.approx(tube_mm / scan_mm * footprint_mm, rel=1e-9)


def test_the_ray_drawing_starts_on_the_mirror():
    model = model_with_mirror(minor_diameter_mm=8.0)
    for angle_deg, paths in zip(scan_angles_deg(model.state), model.trace_fast().paths):
        middle, normal = mirror_plane(angle_deg, 0.0)
        start = np.column_stack([paths.x[0], paths.y[0], paths.z[0] - SOURCE_Z])
        assert (start - middle) @ normal == pytest.approx(0.0, abs=1e-9)
        reach_mm = 4.0 * ROOT_2 * math.sin(REST - math.radians(angle_deg) / 2.0)
        assert np.abs(start[:, 2]).max() == pytest.approx(reach_mm)  # to the ends of the face


def test_the_outline_drawn_is_the_mirrors_at_rest_and_at_the_ends_of_the_scan():
    model = model_with_mirror(minor_diameter_mm=100.0, thickness_mm=2.0)
    outlines = scan_mirror_outlines(model.state)
    assert [faint for _z, _y, faint in outlines] == [False, True, True]
    z, y, _faint = outlines[0]
    assert (z[1] - z[0], y[1] - y[0]) == pytest.approx((100.0, 100.0))  # 45 degrees
    assert math.hypot(z[2] - z[1], y[2] - y[1]) == pytest.approx(2.0)  # the thickness
    assert axis_ranges(model.state)[1][1] > 50.0  # a large mirror is in view
    model.set_scan_mirror(False)
    assert scan_mirror_outlines(model.state) == []


def test_nothing_is_lost_at_the_mirror():
    model = model_with_mirror(minor_diameter_mm=5.0, thickness_mm=1.0)
    assert transmitted_beam_diameter(model.state) == pytest.approx(5.0)
    assert not model.compute_f_number().beam_is_clipped
    assert compute_vignetting(model.state).blockers == []


def test_a_picture_is_imaged_without_the_mirror():
    model = model_with_mirror()
    lit, _notes = _lighting(model.state)
    assert not lit.scan_mirror.enabled and model.state.scan_mirror.enabled


# ------------------------------------------------- analyses that aim at a stop (#134)


def test_relative_illumination_falls_with_the_mirrors_foreshortening():
    """An ideal lens with the image at its focus: the image of a patch of scene covers
    1/cos^3 as much area (the cos^4 law without the lens's own foreshortening). A mirror at
    45 degrees at rest sends a beam whose width along the scan is the face's length times
    cos(45 + angle/2): the light gathered falls as cos(angle/2) - sin(angle/2) as well."""
    model = model_with_mirror(minor_diameter_mm=6.0, max_scan_angle_deg=10.0)
    scanned = compute_vignetting(model.state, 10.0, 5)
    angles = np.radians(scanned.angles_deg)
    foreshortening = np.cos(angles / 2.0) - np.sin(angles / 2.0)
    assert scanned.relative_illumination == pytest.approx(
        foreshortening * np.cos(angles) ** 3, rel=2e-3
    )
    assert scanned.stop_name == "scan mirror" and scanned.stop_chosen
    model.set_scan_mirror(False)
    bare = compute_vignetting(model.state, 10.0, 5)
    assert bare.relative_illumination == pytest.approx(np.cos(angles) ** 4, rel=2e-3)
    assert scanned.relative_illumination[-1] < 0.93 * bare.relative_illumination[-1]


def test_an_underfilled_laser_keeps_its_width_so_only_the_image_area_counts():
    """A laser narrower than the face at every angle sends the same beam whatever the angle,
    so its relative illumination is the image area's cos^3 alone."""
    model = model_with_mirror(minor_diameter_mm=6.0, max_scan_angle_deg=10.0)
    model.set_scan_mirror(underfilled=True, laser_diameter_mm=3.0)
    result = compute_vignetting(model.state, 10.0, 5)
    assert result.relative_illumination == pytest.approx(
        np.cos(np.radians(result.angles_deg)) ** 3, rel=2e-3
    )
    assert result.transmitted == pytest.approx(1.0)


def test_the_teaching_rays_leave_the_mirror_as_the_beams_do():
    model = model_with_mirror(minor_diameter_mm=6.0, max_scan_angle_deg=10.0)
    model.state.selected_field_index = 2  # 10 degrees
    annotations = compute_annotations(model.state)
    chief, low, high = annotations.rays
    # From the middle of the face at the source plane, not from the start of the axis.
    assert chief.z[0] == pytest.approx(SOURCE_Z) and chief.y[0] == pytest.approx(0.0, abs=1e-9)
    # The marginal rays leave the top and bottom of the face at rest (3 mm = half the minor
    # axis, in y at 45 degrees: 3 mm along the face, so 3 mm either side in y and z).
    assert sorted([low.y[0], high.y[0]]) == pytest.approx([-3.0, 3.0])
    assert {round(low.z[0], 6), round(high.z[0], 6)} == {SOURCE_Z - 3.0, SOURCE_Z + 3.0}
    # The chief ray leaves at the beam's angle, so it is not aimed through the stop's centre.
    lens_row = 1
    assert chief.y[lens_row] == pytest.approx(
        (LENS_Z - SOURCE_Z) * math.tan(math.radians(10.0)), rel=1e-6
    )
    assert any("Scan mirror on" in note for note in annotations.notes)
    model.set_scan_mirror(False)
    bare = compute_annotations(model.state)
    assert not any("Scan mirror on" in note for note in bare.notes)
    assert bare.rays[0].z[0] != pytest.approx(SOURCE_Z)  # drawn from the start of the axis


def test_the_pupils_and_cardinal_points_are_those_of_the_lenses():
    model = model_with_mirror()
    scanned = compute_annotations(model.state)
    model.set_scan_mirror(False)
    bare = compute_annotations(model.state)
    for kind in ("stop", "entrance_pupil", "exit_pupil"):
        assert scanned.plane(kind).z_mm == pytest.approx(bare.plane(kind).z_mm, abs=1e-6)
    assert scanned.length("efl").label == bare.length("efl").label


# ------------------------------------------------------------------------------ the scan


def angles_of(model) -> list[float]:
    return [light.angle_deg for light in model.state.fields]


def test_switching_on_takes_the_scan_from_the_fields():
    model = OpticalModel()
    model.state.fields = [
        BeamField(diameter_mm=4.0, angle_deg=angle, offset_mm=1.0, vergence_dioptres=0.5)
        for angle in (0.0, 2.5, 5.0)
    ]
    model.set_scan_mirror(True)
    mirror = model.state.scan_mirror
    assert angles_of(model) == [-5.0, 0.0, 5.0]
    assert mirror.minor_diameter_mm == 4.0
    for light in model.state.fields:
        assert (light.diameter_mm, light.offset_mm, light.vergence_dioptres) == (4.0, 0.0, 0.5)


def test_one_beam_on_the_axis_starts_a_default_scan():
    model = OpticalModel()
    model.set_scan_mirror(True)
    assert angles_of(model) == [-5.0, 0.0, 5.0]
    assert model.state.scan_mirror.minor_diameter_mm == 10.0
    assert model.state.selected_field_index == 1  # still the beam on the axis


def test_every_angle_gets_every_wavelength():
    model = OpticalModel()
    model.state.fields = [
        BeamField(wavelength_nm=920.0),
        BeamField(angle_deg=3.0, wavelength_nm=1040.0),
    ]
    model.state.selected_field_index = 1
    model.set_scan_mirror(True, angle_count=3)
    pairs = [(light.angle_deg, light.wavelength_nm) for light in model.state.fields]
    assert pairs == [(a, w) for a in (-3.0, 0.0, 3.0) for w in (920.0, 1040.0)]
    assert model.state.selected_field.wavelength_nm == 1040.0

    model.set_scan_mirror(max_scan_angle_deg=6.0, angle_count=5)
    assert len(model.state.fields) == 10
    assert {light.wavelength_nm for light in model.state.fields} == {920.0, 1040.0}
    assert model.state.selected_field.wavelength_nm == 1040.0

    model.set_field_value(0, "wavelength_nm", 800.0)  # at every angle
    assert [light.wavelength_nm for light in model.state.fields] == [800.0, 1040.0] * 5
    model.set_field_value(3, "vergence_dioptres", 1.0)  # in every beam
    assert {light.vergence_dioptres for light in model.state.fields} == {1.0}


def test_two_wavelengths_made_equal_stay_two():
    model = OpticalModel()
    model.state.fields = [BeamField(wavelength_nm=500.0), BeamField(wavelength_nm=600.0)]
    model.set_scan_mirror(True)
    model.set_field_value(0, "wavelength_nm", 600.0)  # a slider on its way past
    model.set_field_value(0, "wavelength_nm", 700.0)
    assert [light.wavelength_nm for light in model.state.fields[:2]] == [700.0, 600.0]


def test_switching_off_leaves_the_beams_as_fields():
    model = model_with_mirror(max_scan_angle_deg=4.0)
    beams = list(model.state.fields)
    model.set_scan_mirror(False)
    assert model.state.fields == beams
    model.set_field_value(0, "angle_deg", -1.0)
    model.add_field()
    assert len(model.state.fields) == 4


def test_a_new_minor_axis_resizes_every_beam():
    model = model_with_mirror()
    model.set_scan_mirror(minor_diameter_mm=7.0)
    assert {light.diameter_mm for light in model.state.fields} == {7.0}
    z, y, _faint = scan_mirror_outlines(model.state)[0]
    assert math.hypot(z[1] - z[0], y[1] - y[0]) == pytest.approx(7.0 * ROOT_2)


def test_what_the_scan_sets_cannot_be_set_for_a_beam():
    model = model_with_mirror()
    for attribute in ("angle_deg", "diameter_mm", "offset_mm"):
        with pytest.raises(ValueError, match="scan mirror sets"):
            model.set_field_value(0, attribute, 1.0)
    with pytest.raises(ValueError, match="number of angles"):
        model.add_field()
    with pytest.raises(ValueError, match="number of angles"):
        model.remove_fields([0])
    tools = DesignTools(model)
    with pytest.raises(ValueError, match="scan mirror sets"):
        tools.set_field(0, vergence_dioptres=2.0, angle_deg=1.0)
    assert model.state.fields[0].vergence_dioptres == 0.0  # nothing was changed


def test_the_fields_cannot_fill_the_stop_under_a_mirror():
    model = OpticalModel()
    model.set_stop(0)
    model.set_fields_fill_stop(True)
    model.set_scan_mirror(True)
    assert not model.state.fields_fill_stop
    with pytest.raises(ValueError, match="scan mirror"):
        model.set_fields_fill_stop(True)


def test_object_points_switch_the_mirror_off_and_cannot_have_one():
    model = model_with_mirror()
    model.set_finite_object(True)
    assert not model.state.scan_mirror.enabled
    with pytest.raises(ValueError, match="object points"):
        model.set_scan_mirror(True)


@pytest.mark.parametrize(
    "settings",
    [
        {"minor_diameter_mm": 0.0},
        {"minor_diameter_mm": 1000.0},
        {"thickness_mm": float("nan")},
        {"thickness_mm": -0.1},
        {"max_scan_angle_deg": 60.0},
        {"angle_count": 0},
        {"angle_count": 2.5},
    ],
)
def test_a_setting_out_of_range_is_refused_and_nothing_changes(settings):
    model = OpticalModel()
    fields = list(model.state.fields)
    with pytest.raises(ValueError, match="(?i)scan mirror|number of angles"):
        model.set_scan_mirror(True, **settings)
    assert model.state.scan_mirror == ScanMirror() and model.state.fields == fields


def test_a_whole_number_of_angles_may_be_given_as_a_float():
    model = OpticalModel()
    model.set_scan_mirror(True, angle_count=5.0)
    assert len(model.state.fields) == 5
    assert isinstance(model.state.scan_mirror.angle_count, int)


# ------------------------------------------------------------------------------ files


def test_the_mirror_is_saved_and_sent_to_other_processes():
    model = model_with_mirror(thickness_mm=0.8, minor_diameter_mm=9.0, angle_count=5)
    assert state_from_dict(state_to_dict(model.state)) == model.state
    loaded = project_from_dict(project_to_dict(model.state))
    assert loaded.scan_mirror == model.state.scan_mirror
    assert loaded.fields == model.state.fields


def test_an_older_project_opens_without_a_mirror():
    data = project_to_dict(OpticalModel().state)
    data["format_version"] = 9
    del data["scan_mirror"]
    assert project_from_dict(data).scan_mirror == ScanMirror()


@pytest.mark.parametrize(
    ("where", "key", "value"),
    [("scan_mirror", "thickness_mm", -1.0), ("fields", "angle_deg", 1.0)],
)
def test_a_project_with_a_bad_mirror_is_refused(where, key, value):
    data = project_to_dict(model_with_mirror().state)
    target = data[where][0] if where == "fields" else data[where]
    target[key] = value
    with pytest.raises(ProjectFileError, match="scan_mirror"):
        project_from_dict(data)


@pytest.mark.parametrize("lens_first", [False, True])
def test_a_lens_and_the_scanner_do_not_stick_together(lens_first):
    """#265: the locked source gap of an empty bench put the scanner on the first lens."""
    model = OpticalModel(add_default_lens=False)
    if not lens_first:
        model.set_scan_mirror(enabled=True)
    lens = model.make_paraxial_lens(100.0, 200.0)
    lens.z = model.free_front_z([lens], 200.0)
    model.insert_element(lens)
    if lens_first:
        model.set_scan_mirror(enabled=True)

    assert model.state.source_z == AXIS_START_Z
    assert not model.state.source_gap_locked
    assert model.state.elements[0].z == 200.0
    model.move_element(0, 300.0)
    assert (model.state.source_z, model.state.elements[0].z) == (AXIS_START_Z, 300.0)


def test_a_scanner_switched_on_in_front_of_a_lens_keeps_its_place_and_lock():
    model = OpticalModel(add_default_lens=False)
    model.insert_element(model.make_paraxial_lens(100.0, 200.0))
    model.set_source_gap_locked(False)
    model.set_source_gap(120.0)
    model.set_source_gap_locked(True)
    source_z = model.state.source_z

    model.set_scan_mirror(enabled=True)

    assert model.state.source_z == source_z
    assert model.state.source_gap_locked


def test_a_lens_added_after_the_only_one_was_deleted_leaves_the_scanner_where_it_is():
    model = OpticalModel(add_default_lens=False)
    model.insert_element(model.make_paraxial_lens(100.0, 200.0))
    model.set_source_gap_locked(False)
    model.set_source_gap(120.0)
    model.set_source_gap_locked(True)
    model.set_scan_mirror(enabled=True)
    source_z = model.state.source_z
    model.delete_element(0)

    model.insert_element(model.make_paraxial_lens(100.0, 300.0))

    assert model.state.source_z == source_z
    assert model.state.elements[0].z == 300.0
    assert not model.state.source_gap_locked
