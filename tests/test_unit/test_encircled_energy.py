"""Encircled energy (#229) against the perfect lens of Born and Wolf."""

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import j0, j1

from raycrafter.api import Bench
from raycrafter.core import examples
from raycrafter.core.encircled_energy import compute_encircled_energy
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.state import OpticalState
from tests.whole_glass import open_to_the_rim


def perfect_lens() -> OpticalState:
    state = OpticalState(elements=[make_paraxial_lens(100.0, 100.0)], image_z=200.0)
    state.fields[0].diameter_mm = 10.0
    return state


def test_a_perfect_lens_puts_84_percent_within_the_airy_radius():
    # 1 - J0^2 - J1^2 = 0.838 at the first dark ring. The sum over pixels is 0.002 out.
    result = compute_encircled_energy(perfect_lens())
    at_airy = np.interp(result.airy_radius_um, result.radius_um, result.diffraction)
    assert at_airy == pytest.approx(0.838, abs=0.003)
    np.testing.assert_allclose(result.diffraction, result.limit, atol=0.001)


def airy_share(radius_um: np.ndarray, airy_radius_um: float) -> np.ndarray:
    v = 3.8317059702 * radius_um / airy_radius_um  # the first dark ring is at J1(v) = 0
    return 1.0 - j0(v) ** 2 - j1(v) ** 2


def test_the_limit_on_the_axis_is_the_airy_curve():
    """#577: it is summed over the pupil, as off the axis, and must still be the Airy curve of a
    round pupil. At NA 0.45 an ideal lens spreads equal rays unevenly over direction cosine:
    counted as equal they would be 0.03 out. The singlet's spot is some 50 Airy radii across and
    its wavefront too steep for the rays, so the curve runs far beyond where the sum repeats
    itself."""
    fast = OpticalState(elements=[make_paraxial_lens(100.0, 10.0)], image_z=110.0)
    fast.fields[0].diameter_mm = 10.0
    steep = Bench(empty=True)
    steep.add_lens("LA1509-A", front_z_mm=20.0)
    steep.flip_lens(0)
    steep.set_field(0, diameter_mm=24.0, wavelength_nm=587.6)
    steep.autofocus()
    for state in (perfect_lens(), fast, steep.state()):
        result = compute_encircled_energy(state)
        expected = airy_share(result.radius_um, result.airy_radius_um)
        np.testing.assert_allclose(result.limit, expected, atol=0.004)
        assert np.max(result.limit) <= 1.0
    assert result.diffraction.size == 0  # the last is too steep ...
    assert result.radius_um[-1] > 50.0 * result.airy_radius_um  # ... and shown far out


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


def test_the_perfect_lens_radii_are_right_when_the_spot_is_many_airy_radii_across():
    """#472: LA1509-A flat side first, a 24 mm beam: the spot is about 50 Airy radii across, and
    the curves' step out to it (2 um) was near the Airy radius (2.85 um), so the perfect lens's
    80 % radius read 2.39 um, not 2.10. Against 1 - J0(v)^2 - J1(v)^2, scaled by the result's
    own Airy radius (v = 3.8317 there)."""
    bench = Bench(empty=True)
    bench.add_lens("LA1509-A", front_z_mm=20.0)
    bench.flip_lens(0)
    open_to_the_rim(bench)
    bench.set_field(0, diameter_mm=24.0, wavelength_nm=587.6)
    bench.autofocus()
    result = compute_encircled_energy(bench.state())
    assert result.radius_for_share_um(0.5, "geometric") > 40.0 * result.airy_radius_um

    first_zero = 3.8317059702
    for share in (0.5, 0.8):
        v = brentq(
            lambda value, share=share: 1.0 - j0(value) ** 2 - j1(value) ** 2 - share, 0.1, 5.0
        )
        expected_um = v / first_zero * result.airy_radius_um
        assert result.radius_for_share_um(share, "limit") == pytest.approx(expected_um, rel=0.002)
