"""Linearised refraction (#343): n1 i1 = n2 i2 in place of Snell's law, a session switch."""

import numpy as np
import pytest

from raycrafter.core import OpticalModel, linearised_refraction
from raycrafter.core.linearised_refraction import linearised_direction


@pytest.fixture(autouse=True)
def switch_off_afterwards():
    yield
    linearised_refraction.set_enabled(False)


def _directions(incidence_deg, ratio):
    angle = np.radians(incidence_deg)
    incident = np.array([[np.sin(angle)], [0.0], [np.cos(angle)]])
    normal = np.array([[0.0], [0.0], [1.0]])
    return linearised_direction(incident, normal, ratio)


def test_the_bent_angle_is_the_ratio_times_the_incidence_angle():
    out = _directions(20.0, 1 / 1.5)
    assert np.degrees(np.arcsin(out[0, 0])) == pytest.approx(20.0 / 1.5)
    assert np.linalg.norm(out[:, 0]) == pytest.approx(1.0)


def test_small_angles_agree_with_snell_and_the_normal_ray_goes_straight():
    out = _directions(0.5, 1 / 1.5)
    assert out[0, 0] == pytest.approx(np.sin(np.radians(0.5)) / 1.5, rel=1e-4)
    assert _directions(0.0, 1 / 1.5)[:, 0] == pytest.approx([0.0, 0.0, 1.0])


def test_past_ninety_degrees_is_lost():
    assert np.isnan(_directions(70.0, 1.5)).all()


def test_the_switch_is_off_by_default_and_is_not_in_the_state():
    assert not linearised_refraction.is_enabled()
    assert "linearis" not in " ".join(vars(OpticalModel().state))


def _off_axis_spot_rms_um(enabled):
    linearised_refraction.set_enabled(enabled)
    model = OpticalModel()
    model.state.selected_field.diameter_mm = 20.0
    model.autofocus()
    model.state.selected_field.angle_deg = 8.0
    return model.trace_fast().spot.rms_radius * 1000


def test_the_off_axis_spot_is_smaller_when_linearised():
    # The ACT508-200-A at 8 degrees has coma and astigmatism from the sine.
    assert _off_axis_spot_rms_um(True) < _off_axis_spot_rms_um(False)


def test_the_focal_length_is_unchanged():
    linearised_refraction.set_enabled(True)
    model = OpticalModel()
    model.autofocus()
    assert model.trace_fast().summary.back_focal_length == pytest.approx(190.6, abs=0.3)
