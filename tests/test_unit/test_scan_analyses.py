"""The analyses against scan angle (#375): each sweep turns the first scanning mirror, and
gives what it gives for beams tilted about the mirror's centre, the equivalent design without
a scanner (so no analysis traces a scanned field at rest by mistake). Also #136's checks: the
beam walk on a back aperture behind two mirrors a distance apart, and of a laser off the middle
of a mirror, against hand formulas.
"""

from __future__ import annotations

import copy
import functools
import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import fold_mirrors, placement, scanners
from raycrafter.core.analysis import compute_ray_fan, trace_fast
from raycrafter.core.beam_crossing import compute_beam_crossing
from raycrafter.core.distortion import compute_distortion
from raycrafter.core.encircled_energy import compute_encircled_energy
from raycrafter.core.field_sweep import (
    compute_back_aperture,
    compute_footprint,
    compute_rms_vs_field,
)
from raycrafter.core.fields import chief_ray_angle_deg, largest_field_angle_deg
from raycrafter.core.focal_rays import compute_focal_rays
from raycrafter.core.focus_curves import compute_field_curvature, compute_through_focus
from raycrafter.core.image_simulation import compute_image_simulation
from raycrafter.core.model import OpticalModel
from raycrafter.core.mtf import compute_mtf
from raycrafter.core.optic_builder import build_optic_for_beam
from raycrafter.core.overlays import compute_annotations
from raycrafter.core.plot_geometry import vignetting_notes
from raycrafter.core.polychromatic import compute_polychromatic_spot
from raycrafter.core.seidel import SCANNER_AT_FOCUS_REASON, compute_seidel
from raycrafter.core.state import (
    BeamField,
    BeamProfile,
    MirrorScan,
    OpticalState,
    PlacedAperture,
)
from raycrafter.core.stop import set_stop
from raycrafter.core.telecentricity import compute_incident_angles
from raycrafter.core.vignetting import compute_vignetting
from raycrafter.core.wavefront_map import compute_opd_fan, compute_wavefront_map
from raycrafter.core.wavefront_results import compute_psf, compute_wavefront_vs_field

MIRROR_Z = 40.0
MAX_ANGLE_DEG = 8.0
BEAM_MM = 6.0


@functools.cache
def _model() -> OpticalModel:
    return OpticalModel()


def _achromat(front_z_mm: float):
    """A real (aberrated) catalogue achromat, so that every curve has something to show."""
    return _model().make_lens("AC254-100-A", front_z_mm)


def _designs(turn_deg: float = 90.0, image_z: float | None = None, elements=()):
    """The scanned design (a scanner at MIRROR_Z, then ``elements``) and its equivalent: beams
    tilted about the mirror's centre at the scan angles."""
    mirror = fold_mirrors.make_mirror(MIRROR_Z, turn_deg=turn_deg, diameter_mm=40.0)
    mirror.scan = MirrorScan(MAX_ANGLE_DEG, 3, 0.0)
    scanned = OpticalState(
        elements=[mirror, *elements],
        fields=[BeamField(diameter_mm=BEAM_MM)],
        source_z=0.0,
        source_gap_locked=False,
    )
    scanners.sync_fields(scanned)
    scanned.selected_field_index = len(scanned.fields) - 1  # the scan's +max
    direction_x, direction_y = scanners.scan_direction(mirror)
    tilted_fields = []
    for angle in (-MAX_ANGLE_DEG, 0.0, MAX_ANGLE_DEG):
        slope = math.tan(math.radians(angle))
        tilted_fields.append(
            BeamField(
                diameter_mm=BEAM_MM,
                angle_deg=math.degrees(math.atan(slope * direction_y)),
                angle_x_deg=math.degrees(math.atan(slope * direction_x)),
                round_across_beam=True,  # a turned laser beam stays round across itself
            )
        )
    # The source plane at the mirror's centre, where the scanned beams pivot; the mirror, too
    # large to clip, is left out.
    tilted = OpticalState(
        elements=[copy.deepcopy(element) for element in elements],
        fields=tilted_fields,
        source_z=MIRROR_Z,
        source_gap_locked=False,
        selected_field_index=2,
    )
    for state in (scanned, tilted):
        state.image_z = image_z if image_z is not None else state.image_z
    return scanned, tilted


def _focusing(turn_deg: float = 90.0):
    lens = _achromat(60.0)
    return _designs(turn_deg, image_z=lens.back_z + 97.1, elements=[lens])  # the back focus


def _scan_through_an_ideal_lens(beam_mm: float = BEAM_MM, elements=()):
    """A uniform beam scanned by a wide mirror at the front focal point of an ideal 100 mm lens."""
    lens = _model().make_paraxial_lens(100.0, MIRROR_Z + 100.0)
    scanned, _tilted = _designs(image_z=MIRROR_Z + 200.0, elements=[lens, *elements])
    for light in scanned.fields:
        light.diameter_mm = beam_mm
    return scanned


def test_the_relative_illumination_of_a_scan_is_that_of_the_beam_as_set():
    """An ideal lens images the scan at f tan(angle), so a unit of solid angle covers 1/cos^3 as
    much of the image as on the axis, and an uncut beam is cos^3 as bright: not cos^4, that of a
    scene filling an aperture (#502)."""
    result = compute_vignetting(_scan_through_an_ideal_lens())
    assert result.of_scanned_beam
    np.testing.assert_allclose(result.transmitted, 1.0)
    cosine = np.cos(np.radians(result.angles_deg))
    np.testing.assert_allclose(result.relative_illumination, cosine**3, rtol=1e-4)
    assert any("the beam as it is set" in note for note in vignetting_notes(result))


def test_a_scanned_beam_that_overfills_an_aperture_dims_by_what_it_loses():
    """The beam crosses an aperture between the scanner and the lens off its middle at the edge of
    the scan, so it cuts more of a wide beam there."""
    aperture = _model().make_aperture(MIRROR_Z + 60.0, 20.0)
    scanned = _scan_through_an_ideal_lens(24.0)
    scanned.elements.insert(1, aperture)
    result = compute_vignetting(scanned)
    assert result.transmitted[-1] < 0.9 * result.transmitted[0] < 0.9
    expected = result.transmitted / result.transmitted[0]
    expected *= np.cos(np.radians(result.angles_deg)) ** 3
    np.testing.assert_allclose(result.relative_illumination, expected, rtol=1e-4)


def test_light_that_misses_the_turning_scanner_dims_the_scan():
    scanned = _scan_through_an_ideal_lens(15.0)
    scanned.elements[0].diameter_mm = 10.0
    result = compute_vignetting(scanned)
    np.testing.assert_allclose(result.transmitted, 1.0)  # of what the mirror passes
    fast = [scanners.with_swept_angle(scanned, scanned.fields[0], a) for a in result.angles_deg]
    caught = np.array([scanners.face_power_share(scanned, light) for light in fast])
    assert abs(caught[-1] / caught[0] - 1.0) > 0.01
    expected = caught / caught[0] * np.cos(np.radians(result.angles_deg)) ** 3
    np.testing.assert_allclose(result.relative_illumination, expected, rtol=1e-3)


@pytest.mark.parametrize("selected", [0, 1, 2])
def test_the_teaching_overlays_of_a_scan_pivot_at_the_scanner(selected):
    """With no stop chosen the scanner stands in for it, as wide as the beam, whichever scan
    position is selected (#502). At F of the lens its image, the exit pupil, is at infinity."""
    scanned = _scan_through_an_ideal_lens()
    scanned.selected_field_index = selected
    result = compute_annotations(scanned)
    assert result.stop_stand_in == "fast scanner"
    for kind in ("stop", "entrance_pupil"):
        assert result.plane(kind).z_mm == MIRROR_Z
        assert result.plane(kind).radius_mm == pytest.approx(0.5 * BEAM_MM, rel=1e-6)
    assert result.plane("exit_pupil") is None
    assert any("telecentric" in note for note in result.notes)
    chief, low, high = result.rays
    angle_deg = (-MAX_ANGLE_DEG, 0.0, MAX_ANGLE_DEG)[selected]
    assert abs(chief.y[-1]) == pytest.approx(100.0 * math.tan(math.radians(abs(angle_deg))))
    assert [low.y[-1], high.y[-1]] == pytest.approx([0.0, 0.0], abs=1e-5)


def test_the_exit_pupil_of_a_scan_is_the_scanner_imaged_by_the_lens():
    """The scanner 150 mm in front of a 100 mm lens is imaged 300 mm behind it, twice as large."""
    scanned = _scan_through_an_ideal_lens()
    scanned.elements[1].z = MIRROR_Z + 150.0
    scanned.image_z = MIRROR_Z + 250.0
    pupil = compute_annotations(scanned).plane("exit_pupil")
    assert pupil.z_mm == pytest.approx(MIRROR_Z + 450.0, abs=1e-3)
    assert pupil.radius_mm == pytest.approx(BEAM_MM, rel=1e-5)


def test_the_overlays_of_a_gaussian_scan_are_drawn_at_its_width():
    scanned = _scan_through_an_ideal_lens()
    scanned.beam_profile = BeamProfile.GAUSSIAN  # its rays reach 1.5 times as far
    assert compute_annotations(scanned).plane("stop").radius_mm == pytest.approx(
        0.5 * BEAM_MM, rel=1e-6
    )


def test_a_scan_field_has_its_scan_angle_as_its_field_angle():
    scanned, _tilted = _focusing()
    assert [chief_ray_angle_deg(scanned, light) for light in scanned.fields] == [-8.0, 0.0, 8.0]
    assert largest_field_angle_deg(scanned) == MAX_ANGLE_DEG


@pytest.mark.parametrize("turn_deg", [90.0, 0.0])
def test_field_curvature_against_scan_angle(turn_deg):
    """Tangential and sagittal as for the tilted beams, also when the mirror turns the light
    to the side: the scan plane is then x, the tangential one, which the fans in x give."""
    scanned, tilted = _focusing(turn_deg)
    by_scan, by_tilt = compute_field_curvature(scanned), compute_field_curvature(tilted)
    assert not by_scan.unavailable_reason
    np.testing.assert_allclose(by_scan.angles, by_tilt.angles)
    # The tilted beams' curves take the fans in y as tangential whichever way they lean.
    in_y, in_x = by_tilt.tangential_shift, by_tilt.sagittal_shift
    tangential, sagittal = (in_y, in_x) if turn_deg == 90.0 else (in_x, in_y)
    np.testing.assert_allclose(by_scan.tangential_shift, tangential, atol=1e-6)
    np.testing.assert_allclose(by_scan.sagittal_shift, sagittal, atol=1e-6)
    # Off the axis the tangential focus falls behind the sagittal one (astigmatism).
    assert by_scan.tangential_shift[-1] < by_scan.sagittal_shift[-1] - 0.5


def test_rms_footprint_vignetting_and_wavefront_against_scan_angle():
    scanned, tilted = _focusing()
    scanned.ignore_field_curvature = False  # as the tilted beams are judged
    rms_scan, rms_tilt = compute_rms_vs_field(scanned), compute_rms_vs_field(tilted)
    np.testing.assert_allclose(rms_scan.rms_radius, rms_tilt.rms_radius, rtol=1e-6)
    assert rms_scan.rms_radius[0, -1] != pytest.approx(rms_scan.rms_radius[0, 0], rel=0.1)

    foot_scan, foot_tilt = compute_footprint(scanned), compute_footprint(tilted)
    np.testing.assert_allclose(
        foot_scan.scan_chief_ray_points, foot_tilt.scan_chief_ray_points, atol=1e-9
    )
    # Near f tan(8 degrees) from the axis at the edge of the scan (the plane is a little off
    # the focus, and the pivot in front of the lens).
    assert abs(foot_scan.scan_chief_ray_points[-1, 1]) == pytest.approx(
        100.0 * math.tan(math.radians(8.0)), rel=0.1
    )
    assert foot_scan.grid_angles_deg.size == 0  # one scanner scans a line

    vignetting_scan, vignetting_tilt = compute_vignetting(scanned), compute_vignetting(tilted)
    np.testing.assert_allclose(vignetting_scan.transmitted, vignetting_tilt.transmitted)

    wave_scan, wave_tilt = compute_wavefront_vs_field(scanned), compute_wavefront_vs_field(tilted)
    # To 1e-4: the reference sphere is found from rays that start on different planes.
    np.testing.assert_allclose(wave_scan.rms_waves, wave_tilt.rms_waves, rtol=1e-3)

    angles_scan, angles_tilt = compute_incident_angles(scanned), compute_incident_angles(tilted)
    np.testing.assert_allclose(angles_scan.angles_deg, angles_tilt.angles_deg, atol=1e-6)


def test_sweeps_are_plotted_against_scan_angle():
    """#388: a sweep that turns the first scanner names its axis "scan angle", in the results
    and so in the report's figures and charts; the tilted beams' axis stays "field angle"."""
    from raycrafter.report.chart_specs import rms_vs_field_chart
    from raycrafter.report.figures import draw_distortion_curve, draw_vignetting

    scanned, tilted = _focusing()
    sweeps = (
        compute_rms_vs_field,
        compute_vignetting,
        compute_wavefront_vs_field,
        compute_field_curvature,
        compute_distortion,
    )
    for compute in sweeps:
        assert compute(scanned).angle_label == scanners.SCAN_ANGLE_LABEL == "scan angle (deg)"
        assert compute(tilted).angle_label == scanners.FIELD_ANGLE_LABEL
    distortion = compute_distortion(scanned)
    assert distortion.curve_label == "scan angle (deg)"
    figure = draw_distortion_curve(distortion, 0.0)
    assert figure.axes[0].get_ylabel() == "scan angle (deg)"
    assert draw_vignetting(compute_vignetting(scanned)).axes[0].get_xlabel() == ("scan angle (deg)")
    assert rms_vs_field_chart(compute_rms_vs_field(scanned)).x_label == "scan angle (deg)"


def test_distortion_against_scan_angle():
    """The f-tan curve along the scan, and its scale, as for the tilted beams; the grid is the
    scan's line."""
    scanned, tilted = _focusing()
    by_scan, by_tilt = compute_distortion(scanned), compute_distortion(tilted)
    assert not by_scan.unavailable_reason
    np.testing.assert_allclose(by_scan.angles_deg, by_tilt.angles_deg)
    np.testing.assert_allclose(by_scan.f_tan_percent, by_tilt.f_tan_percent, atol=1e-6)
    assert by_scan.magnification == pytest.approx(by_tilt.magnification, rel=1e-9)
    assert by_scan.object_y.shape == (by_scan.object_y.shape[0], 1)
    assert by_scan.object_y[-1, 0] == pytest.approx(MAX_ANGLE_DEG)


def _relay():
    """A 4f relay of two ideal lenses behind the scanner: the beams cross at F' of the second
    when the mirror is at F of the first."""
    first = placement.make_paraxial_lens(50.0, z=MIRROR_Z + 50.0, diameter_mm=60.0)
    second = placement.make_paraxial_lens(50.0, z=MIRROR_Z + 150.0, diameter_mm=60.0)
    return _designs(image_z=MIRROR_Z + 250.0, elements=[first, second])


def test_beam_crossing_against_scan_angle():
    """The beams swing about the scanner, which is imaged by the relay onto F' of the second
    lens: no walk there."""
    scanned, tilted = _relay()
    by_scan, by_tilt = compute_beam_crossing(scanned), compute_beam_crossing(tilted)
    assert not by_scan.unavailable_reason
    np.testing.assert_allclose(by_scan.centre_mm, by_tilt.centre_mm, atol=1e-9)
    assert by_scan.pivot_name == "Scanning mirror"
    assert by_scan.offsets[0].z_mm == MIRROR_Z
    assert by_scan.least_shift_z_mm == pytest.approx(MIRROR_Z + 200.0, abs=0.01)


def _galvo_pair(gap_mm: float, image_z: float):
    """#136: x and y scanning mirrors ``gap_mm`` apart, the second at F of a 4f relay's first
    lens, a back aperture at F' of the second."""
    first_z = MIRROR_Z
    second_z = MIRROR_Z + gap_mm
    x_mirror = fold_mirrors.make_mirror(first_z, turn_deg=0.0, diameter_mm=30.0)
    y_mirror = fold_mirrors.make_mirror(second_z, turn_deg=90.0, diameter_mm=30.0)
    x_mirror.scan = MirrorScan(MAX_ANGLE_DEG, 5, 0.0)
    y_mirror.scan = MirrorScan(MAX_ANGLE_DEG, 5, 0.0)
    first = placement.make_paraxial_lens(50.0, z=second_z + 50.0, diameter_mm=80.0)
    second = placement.make_paraxial_lens(50.0, z=second_z + 150.0, diameter_mm=80.0)
    back_aperture = PlacedAperture(z=second_z + 200.0, diameter_mm=40.0)
    state = OpticalState(
        elements=[x_mirror, y_mirror, first, second, back_aperture],
        fields=[BeamField(diameter_mm=2.0)],
        source_z=0.0,
        source_gap_locked=False,
        image_z=image_z,
    )
    scanners.sync_fields(state)
    return state


def test_galvo_pair_walk_on_the_back_aperture_matches_the_hand_formula():
    """#136: the second mirror is imaged onto the back aperture, so its scan does not walk
    there; the first mirror, a distance d in front, walks the beam by d tan(angle) at the
    second, which the 4f relay of unit magnification carries to the aperture."""
    gap_mm = 12.0
    state = _galvo_pair(gap_mm, image_z=MIRROR_Z + gap_mm + 230.0)
    aperture_index = len(state.elements) - 1
    # Sweep the first scanner (x), the second at rest: the field (angle, 0).
    state.selected_field_index = state.fields.index(
        next(light for light in state.fields if light.scan_angles_deg == (MAX_ANGLE_DEG, 0.0))
    )
    result = compute_back_aperture(state, aperture_index)
    assert not result.unavailable_reason
    centres = result.scan_centres
    expected = gap_mm * np.tan(np.radians(result.angles_deg))
    walk = np.hypot(centres[:, 0], centres[:, 1])
    np.testing.assert_allclose(walk, np.abs(expected), atol=1e-6)
    assert result.max_walk_mm == pytest.approx(gap_mm * math.tan(math.radians(8.0)), rel=1e-6)

    # The second mirror is at F of the relay's first lens, so it is imaged onto the aperture:
    # the fields scanned by it alone do not walk there; those of the first walk by the formula.
    for light, footprint in zip(state.fields, result.field_footprints):
        first_deg, _second_deg = light.scan_angles_deg
        assert math.hypot(*footprint.centre) == pytest.approx(
            gap_mm * abs(math.tan(math.radians(first_deg))), abs=1e-6
        )


@pytest.mark.parametrize("offset_y_mm, offset_x_mm", [(3.0, 0.0), (-3.0, 0.0), (0.0, 3.0)])
def test_laser_off_the_middle_of_the_scanner_walks_by_the_hand_formula(offset_y_mm, offset_x_mm):
    _laser_off_the_middle_walks(90.0, offset_y_mm, offset_x_mm)


@pytest.mark.parametrize("offset_y_mm, offset_x_mm", [(0.0, 3.0), (0.0, -3.0), (3.0, 0.0)])
def test_laser_off_the_middle_of_a_sideways_scanner_walks_by_its_offset_in_x(
    offset_y_mm, offset_x_mm
):
    """#399: the mirror turns the light to the side (the scan plane is x-z), so the offset in x
    is the one in the plane of the scan, and walks as the hand formula says; one in y lies along
    the pivot and does not."""
    _laser_off_the_middle_walks(0.0, offset_y_mm, offset_x_mm)


def _laser_off_the_middle_walks(turn_deg, offset_y_mm, offset_x_mm):
    """Hand check for #136 and #399 (see the tests above).

    A laser beam off the middle of a scanning mirror that turns about its face (the
    field's offset). Scan lens f1 with the mirror at its front focus, tube lens f2, the back
    aperture at the tube lens's back focus.

    Hand calculation: unfolded, the turned mirror turns the light after it by the scan angle a
    about the pivot, the line across the scan through the mirror's centre on the axis. The
    beam, h off that line in the plane of the scan, stays h from the pivot, so it crosses the
    pivot's plane (which the relay images onto the back aperture) at h / cos(a); the relay
    magnifies by -f2/f1. So the beam's centre there is -(f2/f1) h / cos(a), a walk of
    (f2/f1) h (1/cos(a) - 1): 58.97 um for h = 3 mm, f2/f1 = 2 at 8 degrees. An offset along
    the pivot (across the scan) lies on it and does not walk.
    """
    focal_1, focal_2 = 50.0, 100.0
    scan_lens = placement.make_paraxial_lens(focal_1, z=MIRROR_Z + focal_1, diameter_mm=80.0)
    tube_z = MIRROR_Z + 2.0 * focal_1 + focal_2
    tube_lens = placement.make_paraxial_lens(focal_2, z=tube_z, diameter_mm=80.0)
    back_aperture = PlacedAperture(z=tube_z + focal_2, diameter_mm=40.0)
    scanned, _tilted = _designs(
        turn_deg,
        image_z=back_aperture.z + 30.0,
        elements=[scan_lens, tube_lens, back_aperture],
    )
    scanned.fields = [
        replace(light, offset_mm=offset_y_mm, offset_x_mm=offset_x_mm) for light in scanned.fields
    ]
    result = compute_back_aperture(scanned, len(scanned.elements) - 1, points=9)
    assert not result.unavailable_reason
    angles = np.radians(result.angles_deg)
    magnification = -focal_2 / focal_1
    # The scan plane is y-z for a mirror turning the light up (90 degrees), x-z for sideways (0)
    in_plane_mm, along_pivot_mm = (
        (offset_y_mm, offset_x_mm) if turn_deg == 90.0 else (offset_x_mm, offset_y_mm)
    )
    in_plane, along = (1, 0) if turn_deg == 90.0 else (0, 1)
    np.testing.assert_allclose(
        result.scan_centres[:, in_plane], magnification * in_plane_mm / np.cos(angles), atol=1e-9
    )
    np.testing.assert_allclose(
        result.scan_centres[:, along], magnification * along_pivot_mm, atol=1e-9
    )
    expected_walk = (focal_2 / focal_1) * abs(in_plane_mm) * (1.0 / math.cos(angles[-1]) - 1.0)
    assert result.max_walk_mm == pytest.approx(expected_walk, rel=1e-9, abs=1e-12)
    if in_plane_mm:
        assert result.max_walk_mm == pytest.approx(0.058965435, rel=1e-8)


@pytest.mark.parametrize("gap_mm", [5.0, 12.0])
def test_a_collimated_output_is_imaged_where_the_scan_crosses(gap_mm):
    """#388: with a collimated output the image plane goes to the image of the first scanner,
    where the beams it scans cross (not just behind the last element), and the source plane
    stays in front of the scanners. Behind a unit 4f relay with the second mirror at F, the
    first mirror ``gap_mm`` in front of it is imaged ``gap_mm`` in front of F' (longitudinal
    magnification 1)."""
    from raycrafter.core import focusing

    state = _galvo_pair(gap_mm, image_z=MIRROR_Z + gap_mm + 400.0)
    state.elements.pop()  # the back aperture: the relay's lenses are the last elements
    back_focus_z = state.elements[-1].z + 50.0
    expected_z = back_focus_z - gap_mm
    assert focusing.collimated_image_z(state) == pytest.approx(expected_z, abs=1e-6)
    source_z = state.source_z
    assert focusing.autofocus(state) == pytest.approx(expected_z, abs=1e-6)
    assert state.source_z == source_z
    # There the first scanner's sweep lands on one point.
    state.selected_field_index = state.fields.index(
        next(light for light in state.fields if light.scan_angles_deg == (MAX_ANGLE_DEG, 0.0))
    )
    points = compute_footprint(state).scan_chief_ray_points
    np.testing.assert_allclose(points - points[0], 0.0, atol=1e-6)


def test_galvo_pair_distortion_is_the_hand_formula():
    """Two mirrors scanning x then y, and an ideal lens: the slopes leaving them are
    tan(a) / cos(b) in x and tan(b) in y, so the x lines bow (the pincushion of a galvo pair),
    whatever the gap between the mirrors."""
    state = _galvo_pair(12.0, image_z=0.0)
    lens = placement.make_paraxial_lens(100.0, z=MIRROR_Z + 40.0, diameter_mm=200.0)
    state.elements[2:] = [lens]
    state.image_z = lens.z + 100.0
    result = compute_distortion(state)
    assert not result.unavailable_reason
    first, second = np.radians(result.object_x), np.radians(result.object_y)  # x, then y
    focal_length = abs(result.magnification)
    np.testing.assert_allclose(
        np.abs(result.image_x), focal_length * np.abs(np.tan(first)) / np.cos(second), atol=1e-6
    )
    np.testing.assert_allclose(
        np.abs(result.image_y), focal_length * np.abs(np.tan(second)), atol=1e-6
    )
    assert focal_length == pytest.approx(100.0, rel=1e-6)
    # Largest at the corners: r = f sqrt(tan^2 a / cos^2 b + tan^2 b) for f sqrt(2 tan^2 a).
    expected = math.sqrt((1.0 / math.cos(math.radians(MAX_ANGLE_DEG)) ** 2 + 1.0) / 2.0) - 1.0
    assert result.grid_distortion_percent[0, 0] == pytest.approx(100.0 * expected, rel=1e-4)

    footprint = compute_footprint(state)  # the two-dimensional scan is the two mirrors'
    assert footprint.grid_chief_ray_points.shape == (11, 11, 2)


def _numbers(result) -> dict[str, np.ndarray]:
    """Every number of a result (its numeric attributes, arrays included), by name."""
    numbers = {}
    for name, value in vars(result).items():
        if isinstance(value, (int, float, np.ndarray)) and not isinstance(value, bool):
            array = np.asarray(value)
            if array.dtype.kind in "fc" or (array.dtype.kind == "i" and array.size == 1):
                numbers[name] = array
    return numbers


SINGLE_FIELD_ANALYSES = {
    "mtf": lambda state: compute_mtf(state),
    # On a fixed grid (``pixel_um``) about the chief ray: left to itself, the PSF is centred on
    # its brightest peak, and this field's PSF (Strehl 0.014) has mirror-twin peaks equal to
    # 3e-4: rounding picks between them (the other one on Linux, #441), 37 um apart.
    "psf": lambda state: compute_psf(state, pixel_um=2.0),
    "ray fan": lambda state: compute_ray_fan(state),
    "OPD fan": lambda state: compute_opd_fan(state),
    "wavefront map": lambda state: compute_wavefront_map(state),
    "encircled energy": lambda state: compute_encircled_energy(state),
    "focal rays": lambda state: compute_focal_rays(state),
    "polychromatic spot": lambda state: compute_polychromatic_spot(state),
    "through focus": lambda state: compute_through_focus(state, trace_fast(state)),
}


@pytest.mark.parametrize("name", SINGLE_FIELD_ANALYSES)
def test_every_analysis_of_one_field_traces_its_scan_angle(name):
    """No analysis traces a scanned field at rest by mistake: each gives for the field at
    +8 degrees of scan what it gives for the beam tilted by 8 degrees about the mirror, and
    not what it gives on the axis."""
    analysis = SINGLE_FIELD_ANALYSES[name]
    scanned, tilted = _focusing()
    scanned.ignore_field_curvature = False  # as the one without a scanner is judged
    on_axis = copy.deepcopy(scanned)
    on_axis.selected_field_index = 1  # the scan at 0
    by_scan, by_tilt, at_rest = analysis(scanned), analysis(tilted), analysis(on_axis)
    scan_numbers, tilt_numbers, rest_numbers = (
        _numbers(by_scan),
        _numbers(by_tilt),
        _numbers(at_rest),
    )
    assert scan_numbers
    differs_from_rest = False
    for key, value in scan_numbers.items():
        # To a thousandth of the largest value: the wavefront's reference differs by ~1e-4.
        finite = np.abs(tilt_numbers[key][np.isfinite(tilt_numbers[key])])
        scale = float(finite.max(initial=0.0))
        np.testing.assert_allclose(
            value, tilt_numbers[key], rtol=1e-3, atol=1e-3 * scale + 1e-9, err_msg=key
        )
        # The MTF may have more points for one of them (``mtf_points``).
        if value.shape != rest_numbers[key].shape or not np.allclose(
            value, rest_numbers[key], rtol=1e-3, atol=1e-7, equal_nan=True
        ):
            differs_from_rest = True
    assert differs_from_rest


def test_an_image_simulation_is_refused_with_a_scanner():
    """It images a whole scene at once, which a scanned beam does not (#388)."""
    scanned, _tilted = _focusing()
    reason = compute_image_simulation(scanned).unavailable_reason
    assert reason == scanners.IMAGE_SIMULATION_REASON


def _seidel_behind_a_lens(scan_angle_deg: float) -> OpticalState:
    """An achromat, a scanner in its converging light, and a second achromat."""
    first, second = _achromat(20.0), _achromat(100.0)
    mirror = fold_mirrors.make_mirror(70.0, turn_deg=90.0, diameter_mm=40.0)
    mirror.scan = MirrorScan(scan_angle_deg, 3, 0.0)
    state = OpticalState(
        elements=[first, mirror, second], fields=[BeamField(diameter_mm=BEAM_MM)], source_z=0.0
    )
    state.image_z = second.back_z + 40.0
    scanners.sync_fields(state)
    return state


def test_seidel_with_the_scanner_behind_a_lens_is_that_of_a_stop_at_the_scanner():
    """#388: the beam goes through the first lens on the axis, so that has only S1 and CL. The
    second lens has the terms it has in a design without a scanner whose stop is where the
    scanner is, and whose chief ray leaves the stop at the scan angle."""
    first, second = _achromat(20.0), _achromat(100.0)
    stop = PlacedAperture(z=70.0, diameter_mm=1.0)
    stopped = OpticalState(
        elements=[first, stop, second],
        fields=[BeamField(diameter_mm=BEAM_MM, angle_deg=2.0)],
        source_z=0.0,
    )
    stopped.image_z = second.back_z + 40.0
    # The stop as wide as the beam is there (paraxially, from the scanned design)
    scanned = _seidel_behind_a_lens(5.0)
    optic = build_optic_for_beam(scanned, scanned.selected_field)
    at_scanner = scanned.surface_range(1)[0]
    beam_radius_mm = np.asarray(optic.paraxial.marginal_ray()[0]).ravel()[at_scanner]
    stop.diameter_mm = 2.0 * float(beam_radius_mm)
    set_stop(stopped, 1)
    stopped.fields_fill_stop = True
    optic = build_optic_for_beam(stopped, stopped.selected_field)
    heights, slopes = (np.asarray(each).ravel() for each in optic.paraxial.chief_ray())
    at_stop = stopped.surface_range(1)[0]
    assert heights[at_stop] == pytest.approx(0.0, abs=1e-9)

    scan_angle_deg = math.degrees(math.atan(slopes[at_stop]))
    scanned = _seidel_behind_a_lens(abs(scan_angle_deg))
    assert scanners.scanner_behind_lens(scanned)
    by_scan, by_stop = compute_seidel(scanned), compute_seidel(stopped)
    assert not by_scan.unavailable_reason and not by_stop.unavailable_reason
    assert by_scan.surface_labels == by_stop.surface_labels
    count = len(first.surfaces)
    np.testing.assert_allclose(by_scan.terms[count:], by_stop.terms[count:], rtol=1e-6, atol=1e-12)
    assert np.all(np.abs(by_scan.terms[count:, 1:5]).max(axis=0) > 1e-7)  # something to compare
    np.testing.assert_allclose(by_scan.terms[:count, 0], by_stop.terms[:count, 0], rtol=1e-6)
    assert np.all(by_scan.terms[:count, 1:5] == 0.0)


def test_seidel_is_refused_with_the_scanner_at_a_focus():
    """Turned at a focus, the beam does not move the image: there is no field."""
    state = _seidel_behind_a_lens(5.0)
    optic = build_optic_for_beam(state, state.selected_field)
    heights, slopes = (np.asarray(each).ravel() for each in optic.paraxial.marginal_ray())
    at_scanner = state.surface_range(1)[0]
    # As far behind the scanner as the beam's height falls to 0: move the first lens back.
    state.elements[0].z -= -heights[at_scanner] / slopes[at_scanner]
    assert compute_seidel(state).unavailable_reason == SCANNER_AT_FOCUS_REASON


def test_the_light_from_tissue_is_refused_with_a_scanner():
    """#388: the collection paths launch their own rays from object points, which would see the
    scanners at rest, so the light delivered and every tissue phantom analysis say why not."""
    from raycrafter.core.collection import compute_collection
    from raycrafter.core.scattered_collection import phantom_unavailable_reason
    from raycrafter.core.state import ObjectPoint
    from raycrafter.core.tissue_scattering import ZINTER_2011_LS100

    scanned, _tilted = _focusing()
    scanned.fields = [ObjectPoint(height_y_mm=0.5, numerical_aperture=0.05)]
    scanned.selected_field_index = 0
    scanners.sync_fields(scanned)
    assert len(scanned.fields) == 3  # the object point at each scan angle
    assert compute_collection(scanned).unavailable_reason == scanners.COLLECTION_REASON
    assert phantom_unavailable_reason(scanned, ZINTER_2011_LS100) == scanners.COLLECTION_REASON
    scanned.elements[0].scan = None
    scanners.sync_fields(scanned)
    assert compute_collection(scanned).unavailable_reason != scanners.COLLECTION_REASON


def test_the_tolerance_grid_of_two_scanners_is_their_angles():
    """The tolerance analysis's field grid (``tolerancing._grid_light``): y from the first
    scanner, x from the second; the light in front of them is kept."""
    from raycrafter.core.tolerancing import _grid_light

    state = _galvo_pair(12.0, image_z=MIRROR_Z + 242.0)
    light = state.fields[0]
    assert _grid_light(state, light, (0.5, -1.0), 8.0).scan_angles_deg == (-8.0, 4.0)
    corner = _grid_light(state, light, (1.0, 1.0), 8.0)
    assert corner.scan_angles_deg == (8.0, 8.0)
    assert (corner.angle_deg, corner.angle_x_deg) == (0.0, 0.0)


def test_the_tolerance_grid_of_one_scanner_is_its_scan_line():
    """#388: one scanner scans a line, so the tolerance grid is the five points along it (the
    scan angles 0, +-half, +-full), with no beam tilted in x in front of it; a build is judged
    on them, its focal surface fitted along the line."""
    from raycrafter.core.tolerancing import LINE_POINTS, evaluate_build, field_grid

    scanned, _tilted = _focusing()
    grid = field_grid(scanned)
    assert grid.points == list(LINE_POINTS) and len(grid.points) == 5
    assert not grid.is_symmetric
    assert [light.scan_angles_deg for light in grid.lights] == [
        (0.0,),
        (4.0,),
        (-4.0,),
        (8.0,),
        (-8.0,),
    ]
    assert all(light.angle_x_deg == 0.0 and light.angle_deg == 0.0 for light in grid.lights)
    build = evaluate_build(scanned, grid, {})
    assert np.all(build.strehl > 0.0)
    assert math.isfinite(build.focal_tilt_mrad) and math.isfinite(build.focal_flatness_um)
    # Half the distance between the images of the scan's ends: about f tan(8 degrees).
    assert build.half_field_mm == pytest.approx(100.0 * math.tan(math.radians(8.0)), rel=0.1)


@pytest.mark.parametrize("scanner_count", [1, 2])
def test_the_tolerance_half_field_is_along_the_scan_also_in_x(scanner_count):
    """#388 review: the half field of a tolerance build (the scale error's and the edge
    defocus's length) is measured along the first scanner's scan, also when it scans in x:
    f tan(8 degrees) either way, not 0."""
    from raycrafter.core.tolerance_analyses import _scale_change_percent
    from raycrafter.core.tolerancing import evaluate_build, field_grid

    if scanner_count == 1:
        state, _tilted = _focusing(turn_deg=0.0)  # scans in x
    else:
        state = _galvo_pair(12.0, image_z=0.0)  # the first mirror scans x
        lens = placement.make_paraxial_lens(100.0, z=MIRROR_Z + 40.0, diameter_mm=200.0)
        state.elements[2:] = [lens]
        state.image_z = lens.z + 100.0
    grid = field_grid(state)
    build = evaluate_build(state, grid, {})
    expected = 100.0 * math.tan(math.radians(MAX_ANGLE_DEG))
    assert build.half_field_mm == pytest.approx(expected, rel=0.1)
    assert _scale_change_percent(build, build) == 0.0
