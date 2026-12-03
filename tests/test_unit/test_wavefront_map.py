"""The wavefront map and OPD fan (#229) against a defocused perfect lens."""

import numpy as np
import pytest

from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.state import OpticalState
from raycrafter.core.wavefront_map import compute_opd_fan, compute_wavefront_map

FOCAL_LENGTH_MM = 100.0
LENS_Z_MM = 100.0


def ideal_lens(defocus_mm: float, beam_diameter_mm: float = 10.0) -> OpticalState:
    """An ideal lens with a collimated beam on the axis, the image plane this far behind
    the focus."""
    state = OpticalState(
        elements=[make_paraxial_lens(FOCAL_LENGTH_MM, LENS_Z_MM)],
        image_z=LENS_Z_MM + FOCAL_LENGTH_MM + defocus_mm,
    )
    state.fields[0].diameter_mm = beam_diameter_mm
    return state


def test_a_perfect_lens_in_focus_has_a_flat_wavefront():
    result = compute_wavefront_map(ideal_lens(defocus_mm=0.0))
    assert result.peak_to_valley_waves < 1e-3
    assert result.opd_waves.shape == (65, 65)
    assert np.isnan(result.opd_waves[0, 0])  # the corner is outside the pupil


def test_defocus_is_a_bowl_of_the_expected_depth():
    # A wave converging at angle u to a point dz in front of the reference sphere's centre
    # differs from it at the rim by dz (1 - cos u).
    defocus_mm = 0.5
    state = ideal_lens(defocus_mm)
    rim_angle = np.arctan(5.0 / FOCAL_LENGTH_MM)
    expected_waves = defocus_mm * (1.0 - np.cos(rim_angle)) / (state.fields[0].wavelength_nm * 1e-6)

    fan = compute_opd_fan(state)
    assert abs(fan.tangential_waves[0, 0]) == pytest.approx(expected_waves, rel=0.02)
    np.testing.assert_allclose(fan.tangential_waves, fan.sagittal_waves, atol=1e-6)
    assert fan.tangential_waves[0, fan.pupil.size // 2] == 0.0  # the chief ray

    wavefront_map = compute_wavefront_map(state)
    assert wavefront_map.peak_to_valley_waves == pytest.approx(expected_waves, rel=0.02)
