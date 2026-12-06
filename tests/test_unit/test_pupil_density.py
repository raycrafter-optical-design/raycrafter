"""The pupil amplitude that conserves energy (#236), against independent results.

An ideal (paraxial) lens follows the tangent law, tan(theta) = k rho, so at high NA the rays of
an even grid across its pupil spread unevenly over direction cosine. With l = sin(theta) the
radius in (l, m): J = k^2 / (1 + k^2 rho^2)^2 = k^2 (1 - l^2)^2 and N = cos(theta) =
(1 - l^2)^(1/2), so the amplitude per unit area of (l, m), (J N^e)^-1/2, is
(1 - l^2)^(-1 - e/4) / k, written without any ray (e = ``OBLIQUITY_EXPONENT``).
"""

import math

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core.pupil_density import OBLIQUITY_EXPONENT, cosine_jacobian
from raycrafter.core.wavefront import pupil_grid, trace_wavefronts

WAVELENGTH_NM = 587.6
TANGENT_AT_RIM = 0.8247  # NA 0.636, the SMOD objective of the evaluation
DIAMETER_MM = 6.4
FOCAL_LENGTH_MM = DIAMETER_MM / 2 / TANGENT_AT_RIM
NUMERICAL_APERTURE = TANGENT_AT_RIM / math.hypot(1.0, TANGENT_AT_RIM)


def tangent_law_cosines(x: np.ndarray, y: np.ndarray, k: float):
    """Direction cosines of an ideal lens at pupil points (x, y): tan(theta) = k rho."""
    rho = np.hypot(x, y)
    scale = k / np.sqrt(1.0 + (k * rho) ** 2)
    return scale * x, scale * y


def test_the_jacobian_of_a_linear_map_is_its_determinant_whatever_is_missing():
    x, y, row, column = pupil_grid(33)
    keep = ~((x > 0.3) & (y < 0.1))  # a blocked patch: the rays beside it are one-sided
    x, y, row, column = x[keep], y[keep], row[keep], column[keep]
    jacobian = cosine_jacobian(row, column, x, y, 0.4 * x + 0.1 * y, 0.2 * y - 0.05 * x)
    assert jacobian == pytest.approx(0.4 * 0.2 + 0.1 * 0.05, rel=1e-9)


def test_the_jacobian_of_the_tangent_law_is_k_squared_over_one_plus_k_squared_rho_squared_squared():
    x, y, row, column = pupil_grid(129)
    k = TANGENT_AT_RIM
    jacobian = cosine_jacobian(row, column, x, y, *tangent_law_cosines(x, y, k))
    expected = k**2 / (1.0 + (k * np.hypot(x, y)) ** 2) ** 2
    # The four rays at the ends of the axes have no neighbour in one direction: 2.5 % out.
    assert jacobian == pytest.approx(expected, rel=0.03)
    assert np.median(np.abs(jacobian / expected - 1.0)) < 1e-3
    assert jacobian.max() / jacobian.min() == pytest.approx((1.0 + k**2) ** 2, rel=0.03)


def test_a_grid_that_is_not_the_whole_pupil_has_the_jacobian_of_its_own_steps():
    # The same map on a grid half as wide in x: J is a property of the map, not of the grid.
    line = np.linspace(-0.5, 0.5, 21)
    column, row = np.meshgrid(np.arange(21), np.arange(21))
    x, y = line[column].ravel(), np.linspace(-1.0, 1.0, 21)[row].ravel()
    jacobian = cosine_jacobian(row.ravel(), column.ravel(), x, y, 0.4 * x, 0.2 * y)
    assert jacobian == pytest.approx(0.08, rel=1e-9)


def analytic_tangent_law_mtf(frequency_per_mm: float, samples: int = 1201) -> float:
    """The MTF at a frequency of the pupil of amplitude (1 - l^2 - m^2)^(-1 - e/4) inside the
    NA, by laying the pupil over itself on a fine grid of (l, m): the energy-conserving pupil
    of the tangent law, with no ray in it."""
    along = np.linspace(-NUMERICAL_APERTURE, NUMERICAL_APERTURE, samples)
    shift = WAVELENGTH_NM * 1e-6 * frequency_per_mm
    cosine_l, cosine_m = np.meshgrid(along, along)

    def amplitude(along_l, along_m):
        radius_squared = along_l**2 + along_m**2
        inside = radius_squared <= NUMERICAL_APERTURE**2
        return np.where(
            inside,
            (1.0 - np.minimum(radius_squared, 0.99)) ** (-1.0 - OBLIQUITY_EXPONENT / 4.0),
            0.0,
        )

    overlap = np.sum(amplitude(cosine_l, cosine_m) * amplitude(cosine_l + shift, cosine_m))
    return float(overlap / np.sum(amplitude(cosine_l, cosine_m) ** 2))


def tangent_law_lens() -> Bench:
    bench = Bench(empty=True)
    bench.add_paraxial_lens(FOCAL_LENGTH_MM, front_z_mm=10.0)
    bench.set_field(0, diameter_mm=DIAMETER_MM, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(10.0 + FOCAL_LENGTH_MM)
    return bench


@pytest.mark.parametrize("frequency", [100.0, 300.0, 600.0])
def test_the_mtf_of_an_aberration_free_tangent_law_lens_is_that_of_its_energy_conserving_pupil(
    frequency,
):
    result = tangent_law_lens().mtf()

    expected = analytic_tangent_law_mtf(frequency)
    assert np.interp(frequency, result.frequency, result.tangential) == pytest.approx(
        expected, abs=0.004
    )
    assert np.interp(frequency, result.frequency, result.sagittal) == pytest.approx(
        expected, abs=0.004
    )
    # The same pupil with no aberration is its own diffraction limit.
    assert np.interp(frequency, result.frequency, result.limit_tangential) == pytest.approx(
        expected, abs=0.004
    )


def test_that_mtf_is_well_below_the_airy_mtf_of_an_evenly_bright_pupil():
    # What the MTF was before #236: a pupil even in (l, m), 0.824 at 300 cycles/mm here.
    result = tangent_law_lens().mtf()
    ratio = 300.0 / (2.0 * NUMERICAL_APERTURE / (WAVELENGTH_NM * 1e-6))
    airy = (2 / np.pi) * (math.acos(ratio) - ratio * math.sqrt(1 - ratio**2))
    assert airy - np.interp(300.0, result.frequency, result.tangential) > 0.05


def test_the_mtf_is_the_fourier_transform_of_the_psf():
    bench = tangent_law_lens()
    state = bench.state()
    (wave,) = trace_wavefronts(state, [state.selected_field], 129)
    window_mm, pixels = 0.04, 400  # the sum repeats every 23 um or more: the window is inside
    offsets = (np.arange(pixels) - pixels // 2) * window_mm / pixels
    psf = wave.intensity(offsets, offsets)

    line_spread = psf.sum(axis=0)  # along x: the sagittal MTF
    transform = np.abs(np.fft.rfft(np.fft.ifftshift(line_spread)))
    transform /= transform[0]
    frequencies = np.fft.rfftfreq(pixels, d=window_mm / pixels)
    result = bench.mtf()
    for frequency in (100.0, 300.0, 600.0):
        from_psf = np.interp(frequency, frequencies, transform)
        assert from_psf == pytest.approx(
            np.interp(frequency, result.frequency, result.sagittal), abs=0.01
        )


def test_the_peak_of_a_perfect_psf_is_one_whatever_the_weights():
    state = tangent_law_lens().state()
    (wave,) = trace_wavefronts(state, [state.selected_field], 65)
    strehl, _ = wave.strehl()
    assert strehl == pytest.approx(1.0, abs=2e-3)
    assert wave.psf_ray_weights.max() / wave.psf_ray_weights.min() > 1.3  # uneven, as the law is


def test_a_low_na_lens_keeps_equal_weights():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, front_z_mm=100.0)
    bench.set_field(0, diameter_mm=10.0, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(200.0)
    state = bench.state()
    (wave,) = trace_wavefronts(state, [state.selected_field], 65)
    assert wave.psf_ray_weights == pytest.approx(wave.psf_ray_weights.mean(), rel=0.01)
