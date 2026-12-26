"""The pupil weights on the reference sphere conserve energy (#580), against textbook results.

A thin lens that is the stop, evenly lit by a beam along the axis, leaves a wave of even amplitude
on its own plane whatever aberration W it adds. So the field at the image is the Fresnel integral
of exp(-2 pi i W / lambda) over a disc, with no ray in it:

- the MTF is that pupil laid over itself (Goodman's generalised pupil function),
- with spherical aberration W040 at the paraxial focus the Strehl ratio is
  |integral from 0 to 1 of exp(2 pi i W040 u^2) du|^2, u being the pupil radius squared,
- the PSF summed over the image plane is lambda^2 d^2 / (pi a^2) (d the image distance, a the
  pupil's radius) times the peak of a perfect one: the aberration only moves the light.

1.5 waves over a beam of only 68 Fresnel zones bend the rim's rays by 9 % of their own angle, so the
rays spread over their own directions a third less at the rim than over the reference sphere:
weights from the rays' J put this MTF 0.04 too low and the Strehl ratio at 0.100, not 0.109.
"""

import math

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.wavefront import trace_wavefronts

WAVELENGTH_NM = 587.6
WAVELENGTH_MM = WAVELENGTH_NM * 1e-6
FOCAL_LENGTH_MM = 100.0
PUPIL_RADIUS_MM = 2.0
SPHERICAL_WAVES = 1.5
FREQUENCIES = [5.0, 10.0, 15.0, 20.0, 30.0]  # cycles/mm; the cutoff is 68


def lens_with_spherical_aberration(defocus_mm: float = 0.0) -> Bench:
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=2.0 * PUPIL_RADIUS_MM, wavelength_nm=WAVELENGTH_NM)
    bench.add_aberrated_lens(
        FOCAL_LENGTH_MM,
        front_z_mm=50.0,
        diameter_mm=2.0 * PUPIL_RADIUS_MM,
        w040_waves=SPHERICAL_WAVES,
        wavelength_nm=WAVELENGTH_NM,
    )
    bench.set_stop(0)
    bench.set_image_z(50.0 + FOCAL_LENGTH_MM + defocus_mm)
    return bench


def traced(bench: Bench, quadrature: bool = False) -> PupilWave:
    state = bench.state()
    (wave,) = trace_wavefronts(state, [state.selected_field], 129, quadrature=quadrature)
    return wave


def textbook_mtf(frequency_per_mm: float, defocus_mm: float, samples: int = 1501) -> float:
    """The evenly bright pupil laid over itself, shifted by wavelength x distance x frequency."""
    distance_mm = FOCAL_LENGTH_MM + defocus_mm
    along = np.linspace(-1.3, 1.3, samples)  # in pupil radii
    x, y = np.meshgrid(along, along)
    half_shift = 0.5 * WAVELENGTH_MM * distance_mm * frequency_per_mm / PUPIL_RADIUS_MM

    def pupil(x: np.ndarray) -> np.ndarray:
        rho_squared = x**2 + y**2
        height_squared = PUPIL_RADIUS_MM**2 * rho_squared
        waves = (
            -SPHERICAL_WAVES * rho_squared**2
            + (
                np.sqrt(distance_mm**2 + height_squared)
                - np.sqrt(FOCAL_LENGTH_MM**2 + height_squared)
            )
            / WAVELENGTH_MM
        )
        return np.where(rho_squared <= 1.0, np.exp(2j * np.pi * waves), 0.0)

    overlap = np.sum(pupil(x + half_shift) * np.conj(pupil(x - half_shift)))
    return float(abs(overlap) / np.sum(x**2 + y**2 <= 1.0))


@pytest.mark.parametrize("defocus_mm", [0.0, -1.5])
def test_the_mtf_of_an_aberrated_evenly_lit_lens_is_its_even_pupil_laid_over_itself(defocus_mm):
    result = lens_with_spherical_aberration(defocus_mm).mtf(frequencies=FREQUENCIES)

    expected = [textbook_mtf(frequency, defocus_mm) for frequency in FREQUENCIES]
    assert result.tangential == pytest.approx(expected, abs=0.001)
    assert result.sagittal == pytest.approx(expected, abs=0.001)


def test_the_strehl_ratio_of_spherical_aberration_at_the_paraxial_focus():
    squared_radius = np.linspace(0.0, 1.0, 100001)
    waves = np.exp(2j * np.pi * SPHERICAL_WAVES * squared_radius**2)
    expected = abs(np.trapezoid(waves, squared_radius)) ** 2  # 0.1087
    wave = traced(lens_with_spherical_aberration(), quadrature=True)

    assert wave.can_sum_strehl_over_quadrature
    assert wave.strehl(over_quadrature=True)[0] == pytest.approx(expected, abs=2e-4)
    assert wave.strehl()[0] == pytest.approx(expected, abs=1e-3)  # the grid's staircase


def test_aberration_only_moves_the_light_of_the_psf():
    wave = traced(lens_with_spherical_aberration())

    expected_mm2 = (WAVELENGTH_MM * FOCAL_LENGTH_MM) ** 2 / (math.pi * PUPIL_RADIUS_MM**2)
    assert wave.psf_total_over_peak_mm2 == pytest.approx(expected_mm2, rel=2e-3)
