"""The footprint on the image plane (#45, #78) and RMS spot against field angle (#46).

The physics checks use paraxial lenses, whose chief rays land at f tan(angle) with point
spots, and real lenses pinned to the values of the camera lens lesson (#99).
"""

import json
import math
import re
from types import SimpleNamespace

import numpy as np
import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core import analysis
from raycrafter.core.examples import basic_microscope
from raycrafter.core.field_sweep import (
    DEFAULT_MAX_ANGLE_DEG,
    compute_footprint,
    compute_rms_vs_field,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import (
    field_of_view_heading,
    field_of_view_out_deg,
    field_of_view_sizes_mm,
    field_of_view_text,
    field_of_view_title,
    field_position_text,
    footprint_view_half_width_mm,
)
from raycrafter.core.state import BeamField, ObjectPoint, state_to_dict
from tests.act508 import act508_bench, act508_model

LENS_Z_MM = 300.0


def tan_deg(angle_deg: float) -> float:
    return math.tan(math.radians(angle_deg))


def paraxial_camera(focal_length_mm: float, beam_diameter_mm: float = 10.0) -> OpticalModel:
    """A paraxial lens with the image plane at its focus, and beams at 0 and 2 degrees."""
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(focal_length_mm, LENS_Z_MM, 25.4))
    model.state.fields = [
        BeamField(diameter_mm=beam_diameter_mm),
        BeamField(diameter_mm=beam_diameter_mm, angle_deg=2.0),
    ]
    model.state.image_z = LENS_Z_MM + focal_length_mm
    return model


def scanned_camera(turns_deg: tuple[float, ...]) -> OpticalModel:
    """A beam off a scanner for each turn direction, 5 degrees each way, and a paraxial lens."""
    model = OpticalModel(empty=True)
    for number, turn_deg in enumerate(turns_deg):
        model.insert_element(model.make_mirror(LENS_Z_MM - 60.0 + 20.0 * number, turn_deg=turn_deg))
    model.insert_element(model.make_paraxial_lens(100.0, LENS_Z_MM, 50.0))
    model.state.fields = [BeamField(diameter_mm=2.0)]
    model.state.image_z = LENS_Z_MM + 100.0
    for number in range(len(turns_deg)):
        model.set_mirror_scan(number, max_angle_deg=5.0, angle_count=3)
    return model


# ------------------------------------------------------------------------------ footprint


@pytest.mark.parametrize("focal_length_mm", [50.0, 250.0])
def test_beams_land_at_f_tan_angle_and_the_field_of_view_follows(focal_length_mm):
    state = paraxial_camera(focal_length_mm).state
    result = compute_footprint(state)  # to the largest angle of the fields, 2 degrees

    height_mm = focal_length_mm * tan_deg(2.0)
    assert result.max_angle_deg == 2.0
    assert result.field_chief_ray_points[:, 1] == pytest.approx([0.0, height_mm], abs=1e-9)
    assert result.scan_chief_ray_points[[0, -1], 1] == pytest.approx([-height_mm, height_mm])
    assert result.field_of_view_y_mm == pytest.approx(2.0 * height_mm)
    assert result.max_radius_mm == pytest.approx(height_mm)  # a paraxial lens's spots are points


@pytest.mark.parametrize("angle_deg", [1.0, 5.0])
def test_a_4f_scan_relay_gives_the_objectives_field_of_view(angle_deg):
    # Issue #78: scanner, 50 mm and 200 mm relay lenses, a 16 mm objective at the pupil.
    scan_mm, tube_mm, objective_mm = 50.0, 200.0, 16.0
    model = OpticalModel(empty=True)
    for focal_length_mm, z in ((scan_mm, 100.0), (tube_mm, 350.0), (objective_mm, 550.0)):
        model.insert_element(model.make_paraxial_lens(focal_length_mm, z, 25.4))
    model.state.source_gap_locked = False
    model.state.source_z = 100.0 - scan_mm  # the scanner
    model.state.image_z = 550.0 + objective_mm
    model.state.fields = [BeamField(diameter_mm=3.0)]

    result = compute_footprint(model.state, angle_deg)
    expected_mm = 2.0 * objective_mm * tan_deg(angle_deg) * scan_mm / tube_mm
    assert result.field_of_view_y_mm == pytest.approx(expected_mm, rel=1e-9)


def test_beams_swing_about_where_they_cross_the_source_plane():
    model = paraxial_camera(100.0)
    model.state.source_gap_locked = False
    model.state.source_z = LENS_Z_MM - 100.0  # a scanner at the front focal plane
    model.state.image_z += 30.0  # defocused: the chief ray is parallel to the axis here
    result = compute_footprint(model.state, 2.0)
    assert result.scan_chief_ray_points[-1, 1] == pytest.approx(100.0 * tan_deg(2.0))


def test_beams_swing_about_the_stop_while_they_fill_it():
    model = paraxial_camera(100.0)
    model.insert_element(model.make_aperture(LENS_Z_MM - 100.0, 4.0))
    model.set_stop(0)
    model.set_fields_fill_stop(True)
    model.state.image_z += 30.0
    result = compute_footprint(model.state, 2.0)
    assert result.unaimable_angles_deg == []
    assert result.scan_chief_ray_points[-1, 1] == pytest.approx(100.0 * tan_deg(2.0), abs=1e-4)


def test_the_designs_fields_are_where_the_spot_diagram_has_them():
    model = act508_model()
    model.state.fields.append(BeamField(angle_deg=3.0, wavelength_nm=486.0))
    result = compute_footprint(model.state)
    spots = model.trace_fast().spots
    for ours, theirs in zip(result.field_spots, spots, strict=True):
        np.testing.assert_allclose(ours.position_x, theirs.position_x)
        np.testing.assert_allclose(ours.position_y, theirs.position_y)
    chief_points = model.trace_fast().chief_ray_image_points
    np.testing.assert_allclose(result.field_chief_ray_points, chief_points, atol=1e-12)


def test_a_finite_objects_field_of_view_is_scaled_by_the_magnification():
    state = basic_microscope()  # magnification -20
    distance_mm = state.first_lens_z() - state.source_z
    result = compute_footprint(state, 1.0)
    height_mm = 20.0 * distance_mm * tan_deg(1.0)
    assert result.field_of_view_y_mm == pytest.approx(2.0 * height_mm, rel=1e-6)
    # The point below the axis (a rising chief ray, a positive angle) is imaged above it.
    assert result.scan_chief_ray_points[-1, 1] == pytest.approx(height_mm, rel=1e-6)


def test_a_blocked_chief_ray_leaves_no_field_of_view():
    model = paraxial_camera(50.0)
    model.state.source_gap_locked = False
    model.state.source_z = LENS_Z_MM - 200.0  # beams swung from far off miss the lens
    result = compute_footprint(model.state, 20.0)
    assert math.isnan(result.field_of_view_y_mm)
    assert field_of_view_text(result) == "chief ray blocked within ±20 deg"
    assert math.isfinite(result.max_radius_mm)  # the middle of the scan still lands


def test_with_every_field_on_the_axis_the_scan_has_a_default_range():
    result = compute_footprint(act508_model().state)
    assert result.max_angle_deg == DEFAULT_MAX_ANGLE_DEG
    assert result.angles_deg[result.angles_deg.size // 2] == 0.0


def test_the_footprint_plot_holds_the_detector_and_the_light():
    model = paraxial_camera(50.0)
    result = compute_footprint(model.state)
    assert footprint_view_half_width_mm(result, None) == pytest.approx(1.15 * result.max_radius_mm)
    model.set_detector(diameter_mm=20.0)
    assert footprint_view_half_width_mm(result, model.state.detector) == pytest.approx(11.5)


# ------------------------------------------------------------------- two-dimensional scan


def test_the_grid_of_a_paraxial_lens_is_f_times_the_slopes():
    result = compute_footprint(paraxial_camera(50.0).state, 20.0)
    slopes = np.tan(np.radians(result.grid_angles_deg))
    expected_x, expected_y = np.meshgrid(50.0 * slopes, 50.0 * slopes)
    np.testing.assert_allclose(result.grid_chief_ray_points[..., 0], expected_x, atol=1e-9)
    np.testing.assert_allclose(result.grid_chief_ray_points[..., 1], expected_y, atol=1e-9)
    assert result.field_of_view_x_mm == pytest.approx(result.field_of_view_y_mm)
    assert result.corner_chief_ray_mm == pytest.approx((50.0 * slopes[-1],) * 2)


@pytest.mark.parametrize("fill_stop", [False, True])
def test_a_round_lens_treats_every_direction_alike(fill_stop):
    model = act508_model()
    if fill_stop:
        model.insert_element(model.make_aperture(60.0, 8.0))
        model.set_stop(0)
        model.set_fields_fill_stop(True)
    angle_deg = 6.0
    result = compute_footprint(model.state, angle_deg)
    grid = result.grid_chief_ray_points
    middle = result.grid_angles_deg.size // 2
    # The x scan is the y scan turned a quarter turn.
    np.testing.assert_allclose(grid[middle, :, 0], grid[:, middle, 1], atol=1e-4)
    np.testing.assert_allclose(grid[middle, :, 1], 0.0, atol=1e-4)
    # A corner is the same as a single scan to the angle of its two slopes combined.
    combined_deg = math.degrees(math.atan(math.sqrt(2.0) * tan_deg(angle_deg)))
    radial = compute_footprint(model.state, combined_deg).scan_chief_ray_points[-1, 1]
    assert math.hypot(*result.corner_chief_ray_mm) == pytest.approx(radial, abs=1e-4)


def test_a_finite_objects_grid_is_the_object_grid_magnified():
    state = basic_microscope()  # magnification -20
    distance_mm = state.first_lens_z() - state.source_z
    result = compute_footprint(state, 1.0)
    assert result.field_of_view_x_mm == pytest.approx(40.0 * distance_mm * tan_deg(1.0), rel=1e-6)
    assert result.unaimable_grid_points == 0


def test_the_scan_leaves_the_designs_fields_tilted_in_y_only():
    model = act508_model()
    compute_footprint(model.state, 5.0)
    assert type(model.state.fields[0]) is BeamField


# ------------------------------------------------------------------- RMS against field angle


@pytest.mark.parametrize("focal_length_mm, airy_um", [(50.0, 3.40), (250.0, 16.93)])
def test_paraxial_spots_are_points_and_only_the_airy_radius_differs(focal_length_mm, airy_um):
    result = compute_rms_vs_field(paraxial_camera(focal_length_mm).state, 2.0, 5)
    assert result.angles_deg.tolist() == [0.0, 0.5, 1.0, 1.5, 2.0]
    assert result.rms_radius.max() < 1e-9
    assert result.airy_radius[0] * 1000.0 == pytest.approx(airy_um, abs=0.01)
    assert not result.vignetted.any()


@pytest.mark.parametrize(
    "part_number, rms_um",
    [("LB1471", [13.20, 41.85, 145.59]), ("AC254-050-A", [2.05, 35.91, 146.44])],
)
def test_real_lenses_give_the_lessons_spot_sizes(part_number, rms_um):
    """The values are those of a dense, even sampling of the beam (10 000 rays)."""
    model = OpticalModel(empty=True)
    model.add_lens(part_number)
    model.state.fields = [BeamField(diameter_mm=10.0, wavelength_nm=588.0)]
    model.autofocus()
    result = compute_rms_vs_field(model.state, 10.0, 3)
    assert result.rms_radius[0] * 1000.0 == pytest.approx(rms_um, rel=0.008)


def test_there_is_a_curve_for_each_wavelength_of_the_design():
    model = act508_model()
    model.state.fields = [
        BeamField(wavelength_nm=656.0),
        BeamField(wavelength_nm=486.0),
        BeamField(wavelength_nm=656.0, angle_deg=1.0),
    ]
    model.autofocus()  # on the red, selected, field
    result = compute_rms_vs_field(model.state)
    assert result.wavelengths_nm == [486.0, 656.0]
    assert result.rms_radius.shape == result.vignetted.shape == (2, result.angles_deg.size)
    assert result.rms_radius[0, 0] > 2.0 * result.rms_radius[1, 0]  # blue is out of focus
    assert result.airy_radius[0] < result.airy_radius[1]


def test_the_sweep_agrees_with_the_spot_diagram_at_a_fields_angle():
    model = act508_model()
    model.state.fields[0].angle_deg = 4.0
    result = compute_rms_vs_field(model.state, 4.0, 3)
    assert result.rms_radius[0, -1] == pytest.approx(analysis.trace_spot(model.state).rms_radius)


def test_angles_where_light_is_cut_off_are_marked():
    model = paraxial_camera(50.0)
    model.insert_element(model.make_aperture(LENS_Z_MM + 20.0, 8.0))
    result = compute_rms_vs_field(model.state, 15.0, 4)
    assert result.vignetted[0, -1]
    model.insert_element(model.make_aperture(LENS_Z_MM + 30.0, 0.0))  # closed
    result = compute_rms_vs_field(model.state, 15.0, 4)
    assert np.isnan(result.rms_radius).all() and np.isnan(result.airy_radius).all()
    assert result.vignetted.all()


@pytest.mark.parametrize("off_by_mm", [0.0, 0.05])
def test_light_that_leaves_parallel_has_no_spot_to_judge(off_by_mm):
    """Also where it is a little out of adjustment: its cone would give an Airy radius of many mm,
    which was shown beside the width of the beam."""
    model = paraxial_camera(100.0)
    model.insert_element(model.make_paraxial_lens(50.0, LENS_Z_MM + 150.0 + off_by_mm, 25.4))
    model.state.image_z = LENS_Z_MM + 250.0
    result = compute_rms_vs_field(model.state)
    assert "leaves parallel" in result.unavailable_reason
    assert result.rms_radius.size == result.airy_radius.size == result.angles_deg.size == 0
    assert DesignTools(model).get_rms_vs_field()["note"] == result.unavailable_reason


def test_an_object_on_the_first_lens_cannot_be_swept():
    model = paraxial_camera(50.0)
    model.state.fields = [ObjectPoint(height_y_mm=0.0)]
    model.state.source_z = LENS_Z_MM
    footprint = compute_footprint(model.state)
    sweep = compute_rms_vs_field(model.state)
    assert footprint.unavailable_reason == sweep.unavailable_reason != ""
    assert footprint.angles_deg.size == sweep.angles_deg.size == 0
    assert len(footprint.field_spots) == 1  # the design's own field is still given
    assert math.isnan(footprint.field_of_view_y_mm) and math.isnan(footprint.max_radius_mm)
    assert sweep.rms_radius.shape == (0, 0)


@pytest.mark.parametrize("compute", [compute_footprint, compute_rms_vs_field])
@pytest.mark.parametrize("arguments", [(0.0, 5), (-3.0, 5), (90.0, 5), (5.0, 1), (5.0, 1000)])
def test_a_range_that_makes_no_sense_is_refused(compute, arguments):
    with pytest.raises(ValueError):
        compute(act508_model().state, *arguments)


def test_neither_changes_the_design():
    model = act508_model()
    before = state_to_dict(model.state)
    compute_footprint(model.state)
    compute_rms_vs_field(model.state)
    assert state_to_dict(model.state) == before


# ------------------------------------------------------------------------ scripts and agents


def test_bench_sweeps_the_field_asked_for():
    bench = act508_bench()
    bench.add_field()
    bench.set_field(1, wavelength_nm=850.0, diameter_mm=4.0)
    assert bench.footprint(field_index=1).field_index == 1
    assert bench.rms_vs_field(field_index=1).field_index == 1
    assert bench.selected_field_index == bench.footprint().field_index
    with pytest.raises(ValueError, match="no field 7"):
        bench.footprint(field_index=7)


def test_the_agent_tools_give_json_with_null_for_blocked_light():
    model = paraxial_camera(50.0)
    tools = DesignTools(model)
    footprint = tools.get_footprint(max_angle_deg=2.0, points=3)
    assert footprint["field_of_view_y_mm"] == pytest.approx(100.0 * tan_deg(2.0), abs=1e-4)
    assert [each["angle_deg"] for each in footprint["scan"]] == [-2.0, 0.0, 2.0]
    assert footprint["fields"][1]["chief_ray_image_mm"][1] == pytest.approx(1.746, abs=1e-3)

    model.insert_element(model.make_aperture(LENS_Z_MM + 30.0, 0.0))
    footprint = tools.get_footprint()
    sweep = tools.get_rms_vs_field(points=3)
    assert footprint["field_of_view_y_mm"] is None
    assert footprint["scan"][0]["spot_y_range_mm"] == [None, None]
    assert sweep["curves"][0]["rms_radius_um"] == [None, None, None]
    assert sweep["curves"][0]["vignetted_angles_deg"] == [0.0, 1.0, 2.0]
    json.dumps([footprint, sweep], allow_nan=False)


@pytest.mark.parametrize(
    "sizes, shown",
    [
        ((16.0, 2.17e-15), [16.0, 0.0]),  # rounding beside a real side
        ((1.9e-16, 2.17e-15), [0.0, 0.0]),  # light on one point at every angle
        ((16.0, 2e-7), [16.0, 2e-7]),  # small, but real
        ((3e-5, 2e-5), [3e-5, 2e-5]),
    ],
)
def test_a_field_of_view_that_is_zero_to_rounding_shows_as_zero(sizes, shown):
    result = SimpleNamespace(field_of_view_x_mm=sizes[0], field_of_view_y_mm=sizes[1])
    assert field_of_view_sizes_mm(result) == shown


@pytest.mark.parametrize("turns_deg", [(0.0, 270.0), (90.0, 0.0)])
def test_the_field_of_view_is_right_whichever_way_the_fast_scanner_turns(turns_deg):
    """With the fast scanner along x (Twinkle) both sizes were rounding noise, 3e-05 mm."""
    model = scanned_camera(turns_deg)
    result = compute_footprint(model.state)
    expected_mm = pytest.approx(200.0 * tan_deg(5.0), rel=0.01)
    assert result.field_of_view_x_mm == expected_mm
    assert result.field_of_view_y_mm == expected_mm


@pytest.mark.parametrize("turn_deg, text", [(0.0, "x 17.5, y not"), (90.0, "x not scanned, y 17")])
def test_a_single_scanner_scans_one_direction_and_the_other_is_not_called_blocked(turn_deg, text):
    result = compute_footprint(scanned_camera((turn_deg,)).state)
    assert field_of_view_text(result).startswith(text)


@pytest.mark.parametrize("turn_deg", [30.0, 45.0, 60.0])
def test_the_field_of_view_of_scanners_turned_by_an_odd_angle(turn_deg):
    """One such scanner does move the light along x and along y, of which one read "not scanned";
    of two, the sides of the turned square were read as their shadows, 12.4 mm for 17.5 at 45."""
    side_mm, turn = 200.0 * tan_deg(5.0), math.radians(turn_deg)
    one = compute_footprint(scanned_camera((turn_deg,)).state)
    assert one.field_of_view_x_mm == pytest.approx(side_mm * math.cos(turn), rel=0.01)
    assert one.field_of_view_y_mm == pytest.approx(side_mm * math.sin(turn), rel=0.01)
    two = compute_footprint(scanned_camera((turn_deg, turn_deg + 90.0)).state)
    assert two.field_of_view_x_mm == pytest.approx(side_mm, rel=0.01)
    assert two.field_of_view_y_mm == pytest.approx(side_mm, rel=0.01)


def test_a_scan_position_is_named_by_its_scan_angles():
    """All 25 fields of Twinkle's report were "+0.0 deg", the angle in front of the scanners."""
    names = [field_position_text(light) for light in scanned_camera((0.0, 270.0)).state.fields]
    assert len(set(names)) == len(names) == 9
    assert names[0] == "scan -5, -5 deg" and "scan 0, 0 deg" in names


def test_the_texts_of_a_scan_that_stays_on_one_point_give_no_size():
    result = SimpleNamespace(
        field_of_view_x_mm=1.9e-16,
        field_of_view_y_mm=2.17e-15,
        unavailable_reason="",
        max_angle_deg=5.0,
    )
    assert field_of_view_text(result) == "every angle of ±5 deg lands on one point"
    assert field_of_view_heading(result, []) == ""
    assert field_of_view_title(result, []) == field_of_view_text(result)


def test_the_field_of_view_of_a_scan_relay_is_in_degrees():
    """Every beam of a scan relay lands on the one back aperture: its size in mm was rounding
    noise ("16 × 2.17e-15 mm" in the home page's picture)."""
    model = OpticalModel()
    model.new_design_from_example("Galvo pair, scan and tube lens")
    distortion = model.compute_distortion("chief_ray", "f-tan")
    out_x, out_y = field_of_view_out_deg([distortion])
    # ±5 degrees at the scanners, through a relay that makes angles a third
    assert out_x == pytest.approx(10.0 * abs(distortion.magnification), rel=0.03)
    assert out_y == pytest.approx(out_x, rel=0.03)
    heading = field_of_view_heading(model.compute_footprint(), [distortion])
    assert heading.endswith("° out, ±5° in") and "mm" not in heading


def test_the_angles_in_and_out_of_a_beam_expander_belong_together():
    """An ideal expander that makes angles a third: "0.94 × 0.94° out" was given for "±2° in",
    whose light leaves over 1.33 degrees; the grid's sides are at 2 / sqrt(2) degrees."""
    model = paraxial_camera(50.0)
    model.insert_element(model.make_paraxial_lens(150.0, LENS_Z_MM + 200.0, 50.0))
    model.state.fields[0].angle_deg = 2.0
    distortion = model.compute_distortion("chief_ray", "f-tan")
    heading = field_of_view_heading(model.compute_footprint(), [distortion])
    out_x, out_y, angle_in = map(
        float, re.fullmatch(r"([\d.]+) × ([\d.]+)° out, ±([\d.]+)° in", heading).groups()
    )
    assert out_x == out_y == pytest.approx(2.0 * angle_in / 3.0, rel=0.01)
