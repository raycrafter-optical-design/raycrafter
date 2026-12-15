"""Scanning mirrors part way along the path and the fields they make (#375, ``scanners``)."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from raycrafter.core import OpticalModel, apertures, placement
from raycrafter.core.analysis import trace_fast
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.project_file import ProjectFileError, project_from_dict, project_to_dict
from raycrafter.core.ray_launch import join_rays, launch_fields, trace_rays
from raycrafter.core.state import (
    MirrorScan,
    ScanPattern,
    state_from_dict,
    state_to_dict,
)
from raycrafter.core.user_parts import load_part, part_from_elements, save_part


def scanner_model(*turns_deg: float) -> OpticalModel:
    """An empty bench with one beam and a mirror per turn, each scanning (3 angles, +-5 deg)."""
    model = OpticalModel(empty=True)
    for turn_deg in turns_deg:
        mirror = model.add_mirror(turn_deg=turn_deg)
        model.set_mirror_scan(model.state.elements.index(mirror))
    return model


def angles_of(model: OpticalModel) -> list[tuple[float, ...]]:
    """Each field's scan angles, one per scanner in path order."""
    return [light.scan_angles_deg for light in model.state.fields]


def test_one_scanner_makes_its_angles():
    model = scanner_model(90.0)
    assert angles_of(model) == [(-5.0,), (0.0,), (5.0,)]
    assert model.state.elements[0].usual_name == "Scanning mirror"


@pytest.mark.parametrize(
    ("count", "pattern", "fields"),
    [
        (3, "lines_and_corners", 9),
        (3, "lines_and_outline", 9),
        (3, "grid", 9),
        (5, "lines_and_corners", 13),
        (5, "lines_and_outline", 21),
        (5, "grid", 25),
    ],
)
def test_two_scanners_make_the_pattern(count, pattern, fields):
    """Rob (2026-12-15): the corners are always there; lines and outline is between lines and
    corners and the grid."""
    model = scanner_model(90.0, 0.0)
    for index in (0, 1):
        model.set_mirror_scan(index, angle_count=count)
    model.set_scan_pattern(pattern)
    points = angles_of(model)
    assert len(points) == fields == len(set(points))
    for corner in ((-5.0, -5.0), (-5.0, 5.0), (5.0, -5.0), (5.0, 5.0)):
        assert corner in points
    for angle in np.linspace(-5, 5, count):  # both scan lines through the centre
        assert (angle, 0.0) in points and (0.0, angle) in points


def test_default_pattern_is_lines_and_outline():
    assert scanner_model().state.scan_pattern == ScanPattern.LINES_AND_OUTLINE


def test_wavelengths_multiply_the_scan_and_edits_are_shared():
    model = scanner_model(90.0)
    model.set_field_wavelengths([488.0, 561.0])
    assert len(model.state.fields) == 6
    assert [f.wavelength_nm for f in model.state.fields[:2]] == [488.0, 561.0]
    model.set_field_value(4, "diameter_mm", 3.0)  # every scan point and wavelength of the beam
    assert {f.diameter_mm for f in model.state.fields} == {3.0}
    model.set_field_value(1, "wavelength_nm", 570.0)  # that wavelength at every scan point
    assert [f.wavelength_nm for f in model.state.fields] == [488.0, 570.0] * 3


def test_fields_are_made_by_the_scanners_not_added():
    model = scanner_model(90.0)
    with pytest.raises(ValueError, match="scanning mirrors make the fields"):
        model.add_field()
    with pytest.raises(ValueError, match="scanning mirrors make the fields"):
        model.remove_fields([0])


def test_changing_and_stopping_the_scan_makes_the_fields_again():
    model = scanner_model(90.0)
    model.select_field(2)  # +5
    model.set_mirror_scan(0, max_angle_deg=8.0, angle_count=5)
    assert angles_of(model) == [(-8.0,), (-4.0,), (0.0,), (4.0,), (8.0,)]
    assert angles_of(model)[model.state.selected_field_index] == (4.0,)  # nearest to +5
    model.set_mirror_scan(0, scanning=False)
    assert len(model.state.fields) == 1 and model.state.fields[0].scan_angles_deg == ()


def test_deleting_a_scanner_takes_its_fields():
    model = scanner_model(90.0, 0.0)
    model.delete_element(0)
    assert angles_of(model) == [(-5.0,), (0.0,), (5.0,)]
    model.delete_element(0)
    assert len(model.state.fields) == 1 and model.state.fields[0].scan_angles_deg == ()


def test_too_many_angles_or_fields_are_refused():
    model = scanner_model(90.0, 0.0)
    with pytest.raises(ValueError, match="from 1 to 11"):
        model.set_mirror_scan(0, angle_count=12)
    model.set_mirror_scan(0, angle_count=11)
    model.set_mirror_scan(1, angle_count=9)
    model.set_scan_pattern("grid")  # 99 fields
    before = copy.deepcopy(model.state)
    with pytest.raises(ValueError, match="at most 100"):
        model.set_field_wavelengths([488.0, 561.0])
    assert model.state == before
    with pytest.raises(ValueError, match="at most 100"):
        model.set_mirror_scan(1, angle_count=11)
    assert model.state == before


def test_what_cannot_go_with_a_scanner():
    model = scanner_model(90.0)
    with pytest.raises(ValueError, match="source plane"):
        model.set_scan_mirror(enabled=True)
    with pytest.raises(ValueError, match="laser beam, not a light guide"):
        model.set_light_guide()
    with pytest.raises(ValueError, match="flat"):
        model.set_mirror(0, radius_mm=200.0)
    with pytest.raises(ValueError, match="ZMX"):
        model.save_zmx("never_written.zmx")
    plain = OpticalModel(empty=True)
    plain.add_mirror()
    plain.set_scan_mirror(enabled=True)
    with pytest.raises(ValueError, match="source plane"):
        plain.set_mirror_scan(0)


def test_undo_brings_back_the_scan():
    model = scanner_model()
    model.add_mirror()
    model.record_undo_step()
    model.set_mirror_scan(0)
    model.record_undo_step()
    assert len(model.state.fields) == 3
    model.undo()
    assert len(model.state.fields) == 1 and model.state.elements[0].scan is None
    model.redo()
    assert len(model.state.fields) == 3


def test_project_file_and_state_round_trip():
    model = scanner_model(90.0, 0.0)
    model.set_mirror_scan(1, pivot_depth_mm=2.5, max_angle_deg=7.0)
    model.set_scan_pattern("lines_and_corners")
    loaded = project_from_dict(project_to_dict(model.state))
    assert loaded == model.state
    assert loaded.fields[0].scan_angles_deg == (-5.0, -7.0)
    assert state_from_dict(state_to_dict(model.state)) == model.state


def test_a_file_whose_fields_are_not_the_scan_is_refused():
    model = scanner_model(90.0)
    data = project_to_dict(model.state)
    data["fields"] = data["fields"][:2]
    with pytest.raises(ProjectFileError, match="not those they make"):
        project_from_dict(data)
    data = project_to_dict(model.state)
    data["elements"][0]["scan"] = None
    with pytest.raises(ProjectFileError, match="nothing scans"):
        project_from_dict(data)


def test_a_file_without_the_new_keys_still_loads():
    model = OpticalModel(empty=True)
    model.add_mirror()
    data = project_to_dict(model.state)
    del data["scan_pattern"]
    del data["elements"][0]["scan"]
    del data["fields"][0]["scan_angles_deg"]
    assert project_from_dict(data) == model.state


def test_a_user_part_with_a_scanner_makes_its_fields(tmp_path):
    model = scanner_model(90.0)
    part = part_from_elements("galvo", [copy.deepcopy(model.state.elements[0])])
    loaded = load_part(save_part(part, tmp_path))
    assert loaded.elements[0].scan == MirrorScan(5.0, 3, 0.0)
    fresh = OpticalModel(empty=True)
    galvo = copy.deepcopy(loaded.elements[0])
    galvo.z = 50.0
    fresh.insert_elements([galvo])
    assert len(fresh.state.fields) == 3


def test_fast_trace_and_aiming_carry_the_scan():
    """The side view's trace turns each field's rays by its own angle, and fields that fill a
    stop behind a scanner are aimed through it at every angle."""
    model = scanner_model(90.0)
    lens = placement.make_paraxial_lens(100.0, z=model.state.elements[0].z + 100.0)
    model.insert_element(lens)
    model.state.image_z = lens.z + 100.0
    fast = trace_fast(model.state)
    heights = [y for _x, y in fast.chief_ray_image_points]
    assert heights == pytest.approx(
        [-100.0 * np.tan(np.radians(5.0)), 0.0, 100.0 * np.tan(np.radians(5.0))]
    )
    # An iris behind the lens, filled at every scan angle: the chief rays go through its centre.
    iris = apertures.make_aperture(lens.z + 50.0, 6.0)
    model.insert_element(iris)
    model.set_stop(model.state.elements.index(iris))
    model.set_fields_fill_stop(True)
    optic = build_optic(model.state)
    rays = join_rays(
        launch_fields(model.state, model.state.fields, optic, np.zeros(1), np.zeros(1))
    )
    trace_rays(optic, rays)
    stop_surface = optic.surfaces.surfaces[3]
    assert np.allclose(np.asarray(stop_surface.y), 0.0, atol=1e-6)
    assert np.ptp(np.asarray(rays.M)) > 0.1  # and they leave at their own angles
