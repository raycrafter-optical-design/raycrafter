"""Encircled energy (#229) against the perfect lens of Born and Wolf."""

import numpy as np
import pytest

from raycrafter.core import examples
from raycrafter.core.encircled_energy import compute_encircled_energy
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.state import OpticalState


def perfect_lens() -> OpticalState:
    state = OpticalState(elements=[make_paraxial_lens(100.0, 100.0)], image_z=200.0)
    state.fields[0].diameter_mm = 10.0
    return state


def test_a_perfect_lens_puts_84_percent_within_the_airy_radius():
    # 1 - J0^2 - J1^2 = 0.838 at the first dark ring. The PSF is summed from a 65 x 65 grid of
    # rays, whose stepped rim puts about 0.5 % more light into the rings than a round pupil.
    result = compute_encircled_energy(perfect_lens())
    at_airy = np.interp(result.airy_radius_um, result.radius_um, result.diffraction)
    assert at_airy == pytest.approx(0.838, abs=0.006)
    np.testing.assert_allclose(result.diffraction, result.limit, atol=0.008)


def test_the_rays_of_a_perfect_lens_all_land_at_the_centre():
    result = compute_encircled_energy(perfect_lens())
    assert result.geometric[1] == pytest.approx(1.0)  # all within the first step of radius


def test_a_collimated_output_has_none():
    result = compute_encircled_energy(examples.galilean_beam_expander())
    assert result.unavailable_reason
