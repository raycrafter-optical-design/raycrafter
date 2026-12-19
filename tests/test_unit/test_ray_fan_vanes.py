"""A ray fan along a spider vane is moved just off it, and the plot says so (#394)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from raycrafter.core import ray_fan_vanes
from raycrafter.core.analysis import RAY_FAN_RAYS, compute_ray_fan
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.state import LensAberrations
from raycrafter.report.figures import draw_ray_fan

sys.path.insert(0, str(Path(__file__).parent))
from test_obstruction_analyses import BEAM_MM, perfect_lens  # noqa: E402

VANE_WIDTH_MM = 0.1
EPS = 0.3  # the body, of the beam's diameter
ABERRATIONS = LensAberrations(w040_um=1.0)  # so the fan's errors are not all zero


def lens_with_vanes(vane_count: int, vane_angle_deg: float):
    """The perfect lens of ``test_obstruction_analyses`` with spherical aberration, its
    obstruction held by thin vanes."""
    return perfect_lens(
        EPS,
        ABERRATIONS,
        vane_count=vane_count,
        vane_width_mm=VANE_WIDTH_MM,
        vane_angle_deg=vane_angle_deg,
    )


def rays_outside_the_body(errors: np.ndarray, pupil: np.ndarray) -> np.ndarray:
    """The fan's errors outside the body's shadow (a little margin for the moved line)."""
    return errors[np.abs(pupil) > EPS + 0.05]


def test_fans_along_vanes_at_0_degrees_are_moved_off_them_and_say_so():
    fan = compute_ray_fan(lens_with_vanes(4, 0.0))
    # Without the move, every ray outside the body would be on a vane and NaN.
    assert np.isfinite(rays_outside_the_body(fan.tangential_error, fan.pupil)).all()
    assert np.isfinite(rays_outside_the_body(fan.sagittal_error, fan.pupil)).all()
    assert "spider vane" in fan.note
    # Half the vane's width across, in pupil units of the beam's radius, and a hair.
    expected = 0.5 * VANE_WIDTH_MM / (0.5 * BEAM_MM)
    state = lens_with_vanes(4, 0.0)
    offsets = ray_fan_vanes.fan_offsets(
        state, build_optic(state), state.selected_field, np.linspace(-1, 1, RAY_FAN_RAYS)
    )
    assert offsets.tangential == pytest.approx(expected, rel=1e-3)
    assert offsets.sagittal == pytest.approx(expected, rel=1e-3)
    # The note is on the report's plot too.
    texts = [text.get_text() for text in draw_ray_fan(fan).axes[0].texts]
    assert fan.note in texts


def test_a_bar_along_x_moves_only_the_x_fan():
    state = lens_with_vanes(2, 0.0)  # vanes at 0 and 180 degrees
    offsets = ray_fan_vanes.fan_offsets(
        state, build_optic(state), state.selected_field, np.linspace(-1, 1, RAY_FAN_RAYS)
    )
    assert offsets.tangential == 0.0
    assert offsets.sagittal > 0.0


def test_the_default_vanes_at_45_degrees_move_no_fan():
    with_vanes = compute_ray_fan(lens_with_vanes(4, 45.0))
    without_vanes = compute_ray_fan(lens_with_vanes(0, 45.0))
    assert with_vanes.note == ""
    np.testing.assert_array_equal(with_vanes.tangential_error, without_vanes.tangential_error)
    np.testing.assert_array_equal(with_vanes.sagittal_error, without_vanes.sagittal_error)


def test_a_fan_crossing_a_vane_at_a_slant_is_not_moved():
    """It loses the rays on the vane, as the light does."""
    state = lens_with_vanes(4, 80.0)  # 10 degrees from the y fan
    offsets = ray_fan_vanes.fan_offsets(
        state, build_optic(state), state.selected_field, np.linspace(-1, 1, RAY_FAN_RAYS)
    )
    assert offsets == ray_fan_vanes.FanOffsets()


@pytest.mark.parametrize(
    "settings",
    [
        {"vane_count": 3, "vane_angle_deg": 90.0},  # one vane along +y: half the y fan
        {"vane_count": 3, "vane_angle_deg": 90.0, "centre_x_mm": 0.03},  # the body off centre
        {"vane_count": 3, "vane_angle_deg": 0.0, "centre_y_mm": 0.04},
        {"vane_count": 4, "vane_angle_deg": 0.0, "centre_x_mm": -0.04, "centre_y_mm": 0.02},
    ],
)
def test_a_moved_fan_keeps_its_end_rays_where_the_beam_fills_the_lens(settings):
    """The lens is the beam's width (``perfect_lens`` with aberrations): a fan moved sideways
    runs along the chord, so its end rays are not cut by the rim."""
    state = perfect_lens(EPS, ABERRATIONS, vane_width_mm=VANE_WIDTH_MM, **settings)
    fan = compute_ray_fan(state)
    assert fan.note
    for errors in (fan.tangential_error, fan.sagittal_error):
        assert np.isfinite(rays_outside_the_body(errors, fan.pupil)).all()
        assert np.isfinite(errors[[0, -1]]).all()
