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


def test_an_image_plane_far_from_focus_has_the_geometric_curve_alone():
    """#218: no PSF where the wavefront is too steep for the rays, but the geometric curve of the
    rays on the plane (here a disc of 7.5 mm radius, lit evenly) is still given, and says so."""
    state = perfect_lens()
    state.image_z = 350.0

    result = compute_encircled_energy(state)

    assert not result.unavailable_reason
    assert result.diffraction.size == 0
    assert any("geometric curve alone" in note for note in result.notes)
    half_radius_um = 0.5 * 7500.0  # an even disc has a quarter of the light within half its radius
    assert np.interp(half_radius_um, result.radius_um, result.geometric) == pytest.approx(
        0.25, abs=0.03
    )
