"""Tests of grid distortion (#30).

The physics checks are a paraxial microscope, which has none, and a paraxial lens followed by
a thick flat plate, whose distortion follows from Snell's law. A real pair of doublets is
pinned to a value and compared point by point with Optiland's ``GridDistortion``.
"""

from dataclasses import replace

import numpy as np
import pytest
from matplotlib.figure import Figure
from optiland.analysis.grid_distortion import GridDistortion

from raycrafter.api import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import OpticalModel
from raycrafter.core.distortion import compute_distortion
from raycrafter.core.examples import EXAMPLES, basic_microscope
from raycrafter.core.fields import pivoted, set_finite_object
from raycrafter.core.optic_builder import build_optic_for_object, glass
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.plot_geometry import distortion_title, grid_polylines
from raycrafter.core.prescription import LensSurface
from raycrafter.core.state import BeamField, ObjectPoint, OpticalState, PlacedLens
from raycrafter.report import figures

MAGNIFICATION = -20.0  # of the example microscope
RELAY_MAX_DISTORTION_PERCENT = -0.15086


@pytest.fixture
def microscope():
    return basic_microscope()


@pytest.fixture
def relay():
    """Two achromatic doublets imaging an object 10 mm across, at a fixed image plane."""
    model = OpticalModel(empty=True)
    model.add_lens("AC254-100-A")
    model.add_lens("AC254-050-A")
    model.set_source_gap_locked(False)
    model.set_source_gap(95.0)
    model.state.fields = [ObjectPoint(height_y_mm=5.0, numerical_aperture=0.05)]
    model.state.image_z = 266.9
    return model.state


# ----------------------------------------------------------------------- physics checks


def beams_of_one_lens(source_z: float, pivot_z: float | None) -> OpticalState:
    """Collimated beams of up to 5 degrees into an AC254-100-A, focused at the image plane,
    starting at ``source_z``; ``pivot_z`` None pivots them at the source plane."""
    model = OpticalModel(empty=True)
    model.add_lens("AC254-100-A")
    lens_z = model.state.elements[0].z
    model.state.source_z = source_z
    beam = BeamField(diameter_mm=5.0, angle_deg=5.0, pivot_z_mm=pivot_z)
    model.state.fields = [replace(beam, offset_mm=0.0), beam]
    model.state.image_z = lens_z + 97.1
    return model.state


def test_beams_pivoting_away_from_the_source_plane_keep_their_pivot():
    # The same beams, pivoting 10 mm in front of the lens, written two ways: the source plane at
    # the pivot, or 60 mm in front of it with the pivot given (#490). Before, the grid's beams
    # kept the selected beam's offset at every angle, so they did not pivot there.
    at_pivot = beams_of_one_lens(source_z=-10.0, pivot_z=None)
    lens_z = at_pivot.elements[0].z
    at_pivot.source_z = lens_z - 10.0
    given = beams_of_one_lens(source_z=lens_z - 70.0, pivot_z=lens_z - 10.0)
    given.fields = [pivoted(given, field) for field in given.fields]
    given.selected_field_index = 1

    expected = compute_distortion(at_pivot)
    result = compute_distortion(given)

    assert result.f_tan_percent[-1] != pytest.approx(0.0, abs=1e-3)  # there is some to compare
    # ``pivoted`` rounds offsets to 1e-9 mm, which shows near the axis.
    assert result.f_tan_percent == pytest.approx(expected.f_tan_percent, abs=1e-5)
    assert result.image_y == pytest.approx(expected.image_y, abs=1e-8)


@pytest.mark.parametrize("reference", ["chief_ray", "centroid"])
def test_a_paraxial_pair_has_no_distortion_and_the_exact_magnification(microscope, reference):
    result = compute_distortion(microscope, reference)
    assert result.magnification == pytest.approx(MAGNIFICATION, rel=1e-9)
    assert np.abs(result.grid_distortion_percent).max() < 1e-7
    assert np.abs(result.height_distortion_percent).max() < 1e-7
    assert result.image_x == pytest.approx(MAGNIFICATION * result.object_x, abs=1e-9)
    assert result.image_y == pytest.approx(MAGNIFICATION * result.object_y, abs=1e-9)


def test_a_defocused_image_is_scaled_but_not_distorted(microscope):
    microscope.image_z += 20.0
    result = compute_distortion(microscope)
    assert result.magnification != pytest.approx(MAGNIFICATION, rel=1e-3)
    assert abs(result.max_distortion_percent) < 1e-7


def test_a_flat_plate_behind_the_stop_gives_the_distortion_snells_law_predicts():
    # Object 50 mm in front of a paraxial lens, then a 40 mm glass plate, with 100 mm of air
    # between the lens and the image. The chief ray crosses the middle of the lens unbent, so
    # its image height is the air path times tan(a) plus the plate times tan(a in glass).
    object_distance, plate_thickness, air_path, field_height = 50.0, 40.0, 100.0, 20.0
    lens = make_paraxial_lens(100.0, z=60.0)
    plate = PlacedLens(
        part_number="plate",
        surfaces=[
            LensSurface(radius=np.inf, thickness_after=plate_thickness, material_after="N-BK7"),
            LensSurface(radius=np.inf, thickness_after=0.0, material_after="air"),
        ],
        semi_aperture=60.0,
        z=80.0,
    )
    state = OpticalState(
        elements=[lens, plate],
        fields=[ObjectPoint(height_y_mm=field_height)],
        source_z=lens.z - object_distance,
        source_gap_locked=False,
        image_z=lens.z + air_path + plate_thickness,
    )
    index = float(np.squeeze(glass("N-BK7").n(state.fields[0].wavelength_um)))

    result = compute_distortion(state)

    angle = np.arctan(result.heights[1:] / object_distance)
    image_height = air_path * np.tan(angle) + plate_thickness * np.tan(
        np.arcsin(np.sin(angle) / index)
    )
    magnification = -(air_path + plate_thickness / index) / object_distance
    expected = 100.0 * (image_height / (abs(magnification) * result.heights[1:]) - 1.0)
    assert result.magnification == pytest.approx(magnification, rel=1e-7)
    assert result.height_distortion_percent[1:] == pytest.approx(expected, abs=1e-5)
    assert result.max_distortion_percent == pytest.approx(expected[-1], abs=1e-5)
    assert expected[-1] < -0.5  # barrel, and large enough to be a real check


def test_a_doublet_pair_has_its_known_distortion(relay):
    result = compute_distortion(relay)
    assert result.max_distortion_percent == pytest.approx(RELAY_MAX_DISTORTION_PERCENT, abs=1e-4)


def test_the_grid_agrees_with_optiland(relay):
    optic = build_optic_for_object(relay, relay.selected_field)
    # "f-theta" is Optiland's linear reference. Its default, "f-tan", takes the tangent of an
    # object *height* as if it were an angle, which is wrong for a finite object.
    optiland_data = GridDistortion(optic, num_points=11, distortion_type="f-theta").data

    result = compute_distortion(relay)

    assert result.image_x == pytest.approx(optiland_data["xr"], abs=1e-9)
    assert result.image_y == pytest.approx(optiland_data["yr"], abs=1e-9)
    assert result.ideal_x == pytest.approx(optiland_data["xp"], abs=1e-8)
    assert result.ideal_y == pytest.approx(optiland_data["yp"], abs=1e-8)
    assert np.abs(result.grid_distortion_percent).max() == pytest.approx(
        optiland_data["max_distortion"], abs=1e-6
    )


def test_the_centroid_of_a_real_spot_is_not_quite_the_chief_ray(relay):
    chief = compute_distortion(relay, "chief_ray")
    centroid = compute_distortion(relay, "centroid")
    difference = np.abs(centroid.image_y - chief.image_y).max()
    assert 1e-6 < difference < 0.05


# ---------------------------------------------------------------------------- the grid


def test_the_grid_corners_are_as_far_out_as_the_farthest_field(microscope):
    microscope.fields.append(ObjectPoint(height_x_mm=0.6, height_y_mm=-0.8))
    result = compute_distortion(microscope, grid_points=5)
    assert result.object_x.shape == result.image_y.shape == (5, 5)
    assert np.hypot(result.object_x, result.object_y).max() == pytest.approx(1.0)
    assert result.heights[0] == 0.0 and result.heights[-1] == pytest.approx(1.0)


def test_blocked_points_are_left_out_and_said_to_be(microscope):
    microscope.elements[1].semi_aperture = 2.0  # off-axis chief rays now miss the tube lens
    result = compute_distortion(microscope)
    assert 0 < result.blocked_point_count < result.image_y.size
    assert np.isnan(result.image_y[0, 0]) and np.isfinite(result.image_y[5, 5])
    assert np.isnan(result.height_distortion_percent[-1])
    assert np.isfinite(result.max_distortion_percent)
    assert distortion_title(result).endswith("(some points blocked)")


def beams_on_axis(state):
    state.fields = [BeamField()]


def on_axis_only(state):
    state.fields = [ObjectPoint()]


def object_on_the_lens(state):
    state.source_z = state.elements[0].z


def no_lens(state):
    state.elements = []


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (beams_on_axis, "Tilt a beam off"),
        (on_axis_only, "off the axis"),
        (object_on_the_lens, "on the first lens"),
        (no_lens, "No lens"),
    ],
)
def test_with_nothing_to_image_the_result_says_why(microscope, change, reason):
    change(microscope)
    result = compute_distortion(microscope)
    assert not result.has_grid
    assert reason in result.unavailable_reason == distortion_title(result)
    assert np.isnan(result.max_distortion_percent)
    for kind in ("grid_distortion", "distortion"):
        assert isinstance(figures.draw_named_plot(microscope, kind), Figure)


@pytest.mark.parametrize("arguments", [{"reference": "middle"}, {"grid_points": 1}])
def test_unknown_requests_are_refused(microscope, arguments):
    with pytest.raises(ValueError):
        compute_distortion(microscope, **arguments)


def test_grid_polylines_run_along_every_row_and_column():
    x, y = np.meshgrid([0.0, 1.0], [0.0, 2.0])
    line_x, line_y = grid_polylines(x, y)
    assert np.array_equal(line_x, [0, 1, np.nan, 0, 1, np.nan, 0, 0, np.nan, 1, 1, np.nan], True)
    assert np.array_equal(line_y, [0, 0, np.nan, 2, 2, np.nan, 0, 2, np.nan, 0, 2, np.nan], True)


# --------------------------------------------------------------------- scripts and agents


def test_scripts_and_agents_get_the_distortion(microscope):
    model = OpticalModel(empty=True)
    model.state = microscope
    answer = DesignTools(model).get_distortion()
    assert answer["magnification"] == pytest.approx(MAGNIFICATION)
    assert answer["max_distortion_percent"] == pytest.approx(0.0, abs=1e-6)
    assert answer["object_height_mm"][-1] == pytest.approx(0.5)

    bench = Bench(empty=True)
    bench.add_paraxial_lens(10.0, 30.0)
    bench.set_finite_object(True)
    bench.set_field(0, height_y_mm=0.5)
    assert bench.distortion(grid_points=3).image_y.shape == (3, 3)


# ----------------------------------------------------------------------- beams (angle fields)


def scan_lens(focal_length_mm: float = 100.0, angle_deg: float = 20.0):
    """A paraxial lens at its focus, with beams on the axis and at ``angle_deg``."""
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(focal_length_mm, 50.0, 50.0))
    model.state.fields = [
        BeamField(diameter_mm=5.0),
        BeamField(diameter_mm=5.0, angle_deg=angle_deg),
    ]
    model.state.image_z = 50.0 + focal_length_mm
    return model.state


@pytest.mark.parametrize("reference", ["chief_ray", "centroid"])
def test_a_paraxial_lens_follows_f_tan_and_so_is_pincushion_against_f_theta(reference):
    result = compute_distortion(scan_lens(), reference)
    assert result.is_angle_field and result.mapping == "f-tan"
    assert result.magnification == pytest.approx(100.0, rel=1e-9)
    assert result.angles_deg[[0, -1]].tolist() == [0.0, 20.0]
    assert np.abs(result.f_tan_percent).max() < 1e-7
    assert np.abs(result.grid_distortion_percent).max() < 1e-7
    angles = np.radians(result.angles_deg[1:])
    expected = 100.0 * (np.tan(angles) / angles - 1.0)
    assert result.f_theta_percent[1:] == pytest.approx(expected, abs=1e-5)
    assert result.heights.size == 0


def test_the_f_theta_grid_compares_with_angles():
    result = compute_distortion(scan_lens(), mapping="f-theta")
    assert result.ideal_x == pytest.approx(100.0 * np.radians(result.object_x))
    # The corner: slopes tan(a) in x and y, against a in each, a = 20 / sqrt(2) degrees.
    corner = np.radians(20.0 / np.sqrt(2.0))
    expected = 100.0 * (np.tan(corner) / corner - 1.0)
    assert result.grid_distortion_percent[-1, -1] == pytest.approx(expected, abs=1e-5)
    assert result.max_distortion_percent == pytest.approx(result.f_theta_percent[-1])
    assert distortion_title(result).endswith("(f-θ)")


def test_beams_that_pivot_on_a_plane_imaged_onto_the_image_have_no_scale(microscope):
    # The microscope's beams pivot at the source plane, which it images onto the image plane.
    set_finite_object(microscope, False)
    assert "land on one point" in compute_distortion(microscope).unavailable_reason


def test_a_blocked_beam_on_the_axis_leaves_nothing_to_measure_from():
    model = OpticalModel(empty=True)
    model.state = scan_lens()
    model.insert_element(model.make_aperture(80.0, 0.0))
    assert compute_distortion(model.state).unavailable_reason == "The beam on the axis is blocked"


def test_agents_get_both_curves_for_beams():
    model = OpticalModel(empty=True)
    model.state = scan_lens()
    result = DesignTools(model).get_distortion(mapping="f-theta")
    assert result["mapping"] == "f-theta" and result["focal_length_mm"] == 100.0
    largest = result["max_distortion_percent"]
    assert result["f_theta_percent"][-1] == pytest.approx(largest, abs=1e-4)
    assert result["field_angle_deg"][-1] == 20.0
    with pytest.raises(ValueError, match="mapping"):
        compute_distortion(model.state, mapping="f-sine")


# ------------------------------------------------------------- beams leaving collimated (#124)


def beam_reducer(first_focal_length_mm: float = 100.0, second_focal_length_mm: float = 50.0):
    """Two paraxial lenses a focal-length sum apart, with beams on the axis and at 5 degrees.

    An ideal afocal pair: the angular magnification is -first/second, whatever the angle,
    and it has no distortion in tangents.
    """
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(first_focal_length_mm, 50.0, 50.0))
    model.insert_element(
        model.make_paraxial_lens(
            second_focal_length_mm, 50.0 + first_focal_length_mm + second_focal_length_mm, 50.0
        )
    )
    model.state.fields = [BeamField(diameter_mm=5.0), BeamField(diameter_mm=5.0, angle_deg=5.0)]
    model.state.image_z = 400.0
    return model.state


def test_a_collimated_output_is_measured_on_the_directions_of_the_rays():
    result = compute_distortion(beam_reducer())
    assert result.output_angles
    assert result.magnification == pytest.approx(-2.0, rel=1e-9)  # the angular magnification
    assert np.abs(result.f_tan_percent).max() < 1e-7
    assert np.abs(result.grid_distortion_percent).max() < 1e-7
    # The image coordinates are the slopes of the rays that leave: -2 tan(angle).
    assert result.image_x == pytest.approx(-2.0 * np.tan(np.radians(result.object_x)), abs=1e-9)
    assert result.image_axis_labels == ("output slope x (tan θ)", "output slope y (tan θ)")
    assert distortion_title(result).endswith("(f-tan θ, output angles)")


def test_the_f_theta_rule_for_a_collimated_output_is_zemaxs_tan_of_the_leaving_angle():
    """Zemax: tan(leaving angle) / (m angle) - 1, not the angle itself (#211)."""
    result = compute_distortion(beam_reducer(), mapping="f-theta")
    assert result.image_axis_labels[0] == "output slope x (tan θ)"
    angles = np.radians(result.angles_deg[1:])
    expected = 100.0 * (np.tan(angles) / angles - 1.0)  # the slope is -2 tan, m = -2
    assert result.f_theta_percent[1:] == pytest.approx(expected, abs=1e-5)
    assert result.image_y[-1, -1] == pytest.approx(
        -2.0 * np.tan(np.radians(result.object_y[-1, -1]))
    )
    assert distortion_title(result).endswith("(f-θ, output tan θ vs m·θ)")


@pytest.mark.parametrize("reference", ["chief_ray", "centroid"])
def test_a_lens_that_focuses_is_still_measured_on_the_image_plane(reference):
    result = compute_distortion(scan_lens(), reference)
    assert not result.output_angles
    assert result.image_axis_labels == ("image x (mm)", "image y (mm)")
    assert "output angles" not in distortion_title(result)


def test_the_4f_scan_system_is_no_longer_hundreds_of_percent_off():
    # Its image plane is where the scanner is imaged, so every angle landed within 0.1 mm of
    # the axis and the distortion measured there was 558 %. The leaving angles tell a
    # different story (the Zemax values are in test_zemax_values).
    result = compute_distortion(EXAMPLES["4f scan system"]())
    assert result.output_angles
    assert abs(result.max_distortion_percent) < 0.3
    assert abs(result.magnification) == pytest.approx(0.203727, abs=1e-6)


def test_agents_get_the_angular_magnification_of_a_collimated_output():
    model = OpticalModel(empty=True)
    model.state = beam_reducer()
    result = DesignTools(model).get_distortion()
    assert result["measured_on_output_angles"] is True
    assert result["angular_magnification"] == pytest.approx(-2.0)
    assert "focal_length_mm" not in result
    model.state = scan_lens()
    focusing = DesignTools(model).get_distortion()
    assert focusing["measured_on_output_angles"] is False
    assert focusing["focal_length_mm"] == 100.0 and "angular_magnification" not in focusing


# ------------------------------------------------- a finite object imaged at infinity (#166)


def objective_alone(image_z_mm: float = 330.0) -> OpticalState:
    """The example microscope without its tube lens: the object is at the objective's focal
    plane (f = 10 mm), so each point leaves as a collimated beam, at slope -height / f."""
    model = OpticalModel(empty=True)
    model.state = basic_microscope()
    model.delete_element(1)
    model.state.image_z = image_z_mm
    return model.state


@pytest.mark.parametrize("image_z_mm", [330.0, 430.0])
def test_an_object_imaged_at_infinity_is_measured_on_the_directions_of_the_rays(image_z_mm):
    """Before #166 the scale was the image plane's distance over f, -30 or -40."""
    result = compute_distortion(objective_alone(image_z_mm))
    assert result.output_angles
    assert result.magnification == pytest.approx(-0.1, rel=1e-9)  # slope per mm: -1 / f
    assert np.abs(result.height_distortion_percent).max() < 1e-7
    assert np.abs(result.grid_distortion_percent).max() < 1e-7
    assert result.image_y == pytest.approx(-0.1 * result.object_y, abs=1e-12)
    assert result.image_axis_labels == ("output slope x (tan θ)", "output slope y (tan θ)")
    assert distortion_title(result).endswith("(output angles)")


def test_an_object_imaged_at_a_finite_distance_is_still_measured_on_the_image_plane(microscope):
    assert not compute_distortion(microscope).output_angles  # the tube lens makes an image
    state = objective_alone(300.0)
    state.source_z -= 1.0  # 11 mm from the 10 mm objective: an image 110 mm behind it
    assert not compute_distortion(state).output_angles


def test_a_real_objective_at_infinity_mirrors_the_reversed_lens_with_beams():
    """Reversibility: a point at height h on the front focal plane leaves at the angle a beam
    must come in at, into the lens turned round, to focus at h. So if the turned lens has f-tan
    distortion D for beams, the point's output slope is off by 1 / (1 + D) - 1. Both use a
    stop 0.5 mm from the lens on the focal plane's far side, which the fields fill."""
    stop_gap_mm, stop_diameter_mm, height_mm = 0.5, 8.0, 3.0

    reversed_bench = Bench(empty=True)
    reversed_bench.add_lens("AC254-050-A", front_z_mm=100.0)
    reversed_bench.flip_lens(0)
    reversed_bench.add_aperture(front_z_mm=100.0 - stop_gap_mm, diameter_mm=stop_diameter_mm)
    reversed_bench.set_stop(0)
    reversed_bench.set_fields_fill_stop(True)
    reversed_bench.set_field(0, angle_deg=0.0, wavelength_nm=550.0)
    summary = reversed_bench.summary()
    focal_length_mm = summary.effective_focal_length_mm
    back_focal_length_mm = summary.back_focal_length_mm
    reversed_bench.set_image_z(reversed_bench.elements[-1].back_z_mm + back_focal_length_mm)
    reversed_bench.set_field(0, angle_deg=float(np.degrees(np.arctan(height_mm / focal_length_mm))))
    beam_percent = reversed_bench.distortion().f_tan_percent[-1]

    bench = Bench(empty=True)
    bench.add_lens("AC254-050-A", front_z_mm=100.0)
    back_z_mm = bench.elements[0].back_z_mm
    bench.add_aperture(front_z_mm=back_z_mm + stop_gap_mm, diameter_mm=stop_diameter_mm)
    bench.set_stop(1)
    bench.set_fields_fill_stop(True)
    bench.set_finite_object(True)
    bench.lock_source_gap(False)
    bench.set_source_gap(back_focal_length_mm)  # the reversed lens's back focal plane
    bench.set_field(0, height_y_mm=height_mm, numerical_aperture=0.01, wavelength_nm=550.0)
    bench.set_image_z(back_z_mm + 300.0)
    result = bench.distortion()

    assert result.output_angles
    assert result.magnification == pytest.approx(-1.0 / focal_length_mm, rel=1e-9)  # slope: -h / f
    expected_percent = 100.0 * (1.0 / (1.0 + beam_percent / 100.0) - 1.0)
    assert abs(beam_percent) > 0.05  # large enough to mean something
    assert result.height_distortion_percent[-1] == pytest.approx(expected_percent, abs=2e-4)


def test_agents_get_the_output_slope_per_mm_of_an_object_imaged_at_infinity(microscope):
    model = OpticalModel(empty=True)
    model.state = objective_alone()
    result = DesignTools(model).get_distortion()
    assert result["measured_on_output_angles"] is True
    assert result["output_slope_per_mm"] == pytest.approx(-0.1)
    assert "magnification" not in result
    model.state = microscope
    imaging = DesignTools(model).get_distortion()
    assert imaging["measured_on_output_angles"] is False
    assert imaging["magnification"] == pytest.approx(MAGNIFICATION)
