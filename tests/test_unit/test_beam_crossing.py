"""Where scanned beams cross behind the lenses, against what paraxial optics says."""

import numpy as np
import pytest

from raycrafter.core import OpticalModel
from raycrafter.core.beam_crossing import NEAR_AXIS_DEG, compute_beam_crossing
from raycrafter.core.state import BeamProfile
from raycrafter.report import build_report_html

SCAN_F_MM, TUBE_F_MM = 75.0, 300.0
FIRST_LENS_Z = 100.0
TUBE_REAR_F_Z = FIRST_LENS_Z + SCAN_F_MM + 2 * TUBE_F_MM  # F' of the tube lens


def paraxial_relay(source_z: float = FIRST_LENS_Z - SCAN_F_MM, angles=(0.0, 4.0, 8.0)):
    """A 4f relay of ideal lenses, with beams at ``angles`` and the source plane at
    ``source_z`` (by default at the scan lens's front focal point)."""
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(SCAN_F_MM, z=FIRST_LENS_Z))
    model.insert_element(
        model.make_paraxial_lens(TUBE_F_MM, z=FIRST_LENS_Z + SCAN_F_MM + TUBE_F_MM)
    )
    state = model.state
    state.source_gap_locked = False
    state.source_z = source_z
    state.image_z = TUBE_REAR_F_Z
    state.fields[0].diameter_mm = 4.0
    state.fields[0].angle_deg = angles[0]
    for angle in angles[1:]:
        model.add_field()
        state.selected_field.angle_deg = angle
    return model


def test_the_beams_of_an_ideal_4f_relay_all_cross_at_the_tube_lens_focus():
    result = compute_beam_crossing(paraxial_relay().state)
    assert not result.unavailable_reason
    assert result.crossing_z_mm[1:] == pytest.approx(TUBE_REAR_F_Z, abs=1e-3)
    assert result.max_shift_mm(TUBE_REAR_F_Z) == pytest.approx(0.0, abs=1e-6)
    assert result.least_shift_z_mm == pytest.approx(TUBE_REAR_F_Z, abs=0.01)
    assert result.rear_focal.z_mm == pytest.approx(TUBE_REAR_F_Z)
    assert all(offset.is_on_it for offset in result.offsets)
    assert not result.pivot_is_off_focus and not result.moves_noticeably


def test_a_source_plane_off_the_focus_moves_the_crossing_by_the_magnification_squared():
    offset_mm = -10.0  # in front of F
    result = compute_beam_crossing(paraxial_relay(FIRST_LENS_Z - SCAN_F_MM + offset_mm).state)
    expected_z = TUBE_REAR_F_Z + offset_mm * (TUBE_F_MM / SCAN_F_MM) ** 2  # Newton: 160 mm
    assert result.crossing_z_mm[1:] == pytest.approx(expected_z, abs=1e-3)
    assert result.offsets[0].offset_mm == pytest.approx(offset_mm)
    assert result.pivot_is_off_focus and result.moves_noticeably

    # On F' the beam at angle a is displaced by 10 mm x M x tan(a).
    widest = np.tan(np.radians(8.0))
    assert result.max_shift_mm(TUBE_REAR_F_Z) == pytest.approx(10.0 * 4.0 * widest, rel=1e-6)


def test_the_sweep_covers_the_fields_angles_and_the_near_axis_one():
    result = compute_beam_crossing(paraxial_relay(angles=(0.0, -6.0)).state)
    assert result.angles_deg[0] == 0.0 and result.angles_deg[-1] == 6.0
    assert NEAR_AXIS_DEG in result.angles_deg
    assert result.field_angles_deg == (3.0, 6.0)  # one angle off the axis: its half too


def test_real_lenses_cross_wide_beams_short_of_the_near_axis_ones():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_lens("AC508-075-A", front_z=88.39))
    model.insert_element(model.make_lens("AC508-300-AB", front_z=461.97))
    model.flip_lens(1)
    state = model.state
    state.source_gap_locked = False
    state.source_z = 14.21  # the scan lens's front focal point
    state.image_z = 773.9
    state.fields[0].diameter_mm = 4.0
    model.add_field()
    state.selected_field.angle_deg = 8.8

    result = compute_beam_crossing(state)
    assert result.offsets[0].is_on_it
    assert result.rear_focal.z_mm == pytest.approx(773.9, abs=0.1)
    near = result.crossing_z_mm[result.index_of(NEAR_AXIS_DEG)]
    assert near == pytest.approx(773.9, abs=2.0)
    assert result.crossing_z_mm[-1] == pytest.approx(688.3, abs=1.0)  # pupil aberration
    assert result.max_shift_mm(result.rear_focal.z_mm) == pytest.approx(3.18, abs=0.05)
    assert result.moves_noticeably and not result.pivot_is_off_focus


def test_a_blocked_beam_is_left_out():
    model = paraxial_relay(angles=(0.0, 4.0, 30.0))  # the widest misses the lenses
    result = compute_beam_crossing(model.state)
    assert result.share_through[-1] == 0.0 and np.isnan(result.centre_mm[-1])
    assert np.isfinite(result.max_shift_mm(TUBE_REAR_F_Z))
    assert "no light gets through" in build_report_html(model)


@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda model: model.remove_fields([1, 2]), "two or more angles"),
        (lambda model: model.set_finite_object(True), "two or more angles"),
        (lambda model: model.delete_element(1), "not collimated"),
    ],
)
def test_it_applies_only_to_beams_at_several_angles_leaving_collimated(change, reason):
    model = paraxial_relay()
    change(model)
    assert reason in compute_beam_crossing(model.state).unavailable_reason
    assert 'data-key="beam_crossing"' not in build_report_html(model)


def test_the_report_says_when_the_source_plane_is_off_the_focus():
    on_focus = build_report_html(paraxial_relay())
    assert 'data-key="beam_crossing"' in on_focus and 'class="warning"' not in on_focus

    off_focus = build_report_html(paraxial_relay(FIRST_LENS_Z - SCAN_F_MM - 10.0))
    assert 'class="warning"' in off_focus and 'id="beam-crossing"' in off_focus
    assert "The source plane is 10.00 mm in front of F of" in off_focus


def test_the_share_let_through_counts_each_ray_by_its_brightness():
    shares = {}
    for profile in ("uniform", "gaussian"):
        model = paraxial_relay()
        model.set_beam_profile(profile)
        model.state.lenses[1].semi_aperture = 15.0  # cuts the oblique beams, at their edge
        shares[profile] = compute_beam_crossing(model.state).share_through
    cut = (shares["uniform"] < 1.0) & (shares["uniform"] > 0.5)
    assert cut.any()
    assert (shares["gaussian"][cut] > shares["uniform"][cut]).all()


def test_the_width_of_a_gaussian_beam_is_its_1_e2_diameter():
    """The report gives the beam's movement as a share of its width."""
    model = paraxial_relay()
    uniform_mm = compute_beam_crossing(model.state).beam_diameter_mm(TUBE_REAR_F_Z)
    assert uniform_mm == pytest.approx(16.0, rel=0.02)  # 4x of 4 mm
    model.state.beam_profile = BeamProfile.GAUSSIAN
    for fill_factor, width_mm in ((0.5, 8.0), (1.0, 16.0), (2.0, 16.0)):  # 2: cut at its edge
        model.state.gaussian_fill_factor = fill_factor
        result = compute_beam_crossing(model.state)
        assert result.beam_diameter_mm(TUBE_REAR_F_Z) == pytest.approx(width_mm, rel=0.02)
