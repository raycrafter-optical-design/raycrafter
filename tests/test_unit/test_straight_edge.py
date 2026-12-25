"""The PSF, Strehl ratio, encircled energy and light through where a straight edge cuts the beam
(#591), against closed forms.

An ideal lens behind a w x h rectangle, in a wider beam: the PSF is sinc^2(w x / (lambda z))
sinc^2(h y / (lambda z)), and with the image plane out of focus the light at its middle is the
product of two Fresnel integrals, one for each way across the rectangle.
"""

import numpy as np
import pytest
from scipy.special import fresnel

from raycrafter import Bench
from raycrafter.core.encircled_energy import compute_encircled_energy
from raycrafter.core.pupil_density import side_shares
from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.wavefront import (
    PSF_PUPIL_SAMPLES,
    SWEEP_PUPIL_SAMPLES,
    pupil_grid,
    trace_wavefronts,
)

WAVELENGTH_NM = 587.6
WAVELENGTH_MM = WAVELENGTH_NM * 1e-6
FOCAL_LENGTH_MM = 100.0
BEAM_MM = 10.0


def bench_behind_a_rectangle(width_mm: float, height_mm: float, defocus_mm: float = 0.0) -> Bench:
    bench = Bench(empty=True)
    bench.add_paraxial_lens(FOCAL_LENGTH_MM, front_z_mm=100.0)
    bench.add_aperture(99.9, width_mm=width_mm, height_mm=height_mm)
    bench.set_field(0, diameter_mm=BEAM_MM, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(100.0 + FOCAL_LENGTH_MM + defocus_mm)
    return bench


def traced(bench: Bench, samples: int = PSF_PUPIL_SAMPLES) -> PupilWave:
    state = bench.state()
    (wave,) = trace_wavefronts(state, [state.selected_field], samples)
    return wave


def light_in_the_middle(width_mm: float, height_mm: float, defocus_mm: float) -> float:
    """Of a perfect image's: |the mean of exp(i pi x^2 (1 / z - 1 / f) / lambda)|^2, each way."""
    curvature = abs(1.0 / (FOCAL_LENGTH_MM + defocus_mm) - 1.0 / FOCAL_LENGTH_MM)
    result = 1.0
    for size in (width_mm, height_mm):
        reach = 0.5 * size * np.sqrt(2.0 * curvature / WAVELENGTH_MM)
        sine, cosine = fresnel(reach)
        result *= (sine**2 + cosine**2) / reach**2
    return result


@pytest.mark.parametrize(("width_mm", "height_mm"), [(8.0, 4.0), (6.0, 6.0)])
def test_the_psf_behind_a_rectangle_is_sinc_squared_and_the_light_through_its_area(
    width_mm, height_mm
):
    """The PSF was 1.1 % too narrow, up to 0.010 off, and the light through 0.417 for 0.407."""
    wave = traced(bench_behind_a_rectangle(width_mm, height_mm))
    offsets = np.linspace(0.0, 2.0 * WAVELENGTH_MM * FOCAL_LENGTH_MM / height_mm, 41)

    along_x = wave.intensity(offsets, np.zeros(1))[0]
    along_y = wave.intensity(np.zeros(1), offsets)[:, 0]

    scaled = offsets / (WAVELENGTH_MM * FOCAL_LENGTH_MM)
    assert along_x == pytest.approx(np.sinc(width_mm * scaled) ** 2, abs=0.002)
    assert along_y == pytest.approx(np.sinc(height_mm * scaled) ** 2, abs=0.002)
    area = width_mm * height_mm / (np.pi * (BEAM_MM / 2.0) ** 2)
    # Without the half step of the search for the edge (``LightBox.left_outside``) it was 0.997.
    assert wave.fraction_through == pytest.approx(area, rel=0.002)


@pytest.mark.parametrize(
    ("samples", "tolerance"), [(SWEEP_PUPIL_SAMPLES, 0.004), (PSF_PUPIL_SAMPLES, 0.0015)]
)
@pytest.mark.parametrize(("width_mm", "height_mm"), [(8.0, 4.0), (6.0, 6.0)])
def test_the_strehl_ratio_behind_a_rectangle_is_fresnels(width_mm, height_mm, samples, tolerance):
    """0.4 mm out of focus. The 33 rays of the sweep and of tolerancing gave 0.272 for 0.311, and
    65 rays 0.314 while the strip the search for the edge leaves out was not counted."""
    wave = traced(bench_behind_a_rectangle(width_mm, height_mm, 0.4), samples)

    middle = wave.intensity(np.zeros(1), np.zeros(1))[0, 0]

    assert middle == pytest.approx(light_in_the_middle(width_mm, height_mm, 0.4), abs=tolerance)


def test_the_encircled_energy_behind_a_rectangle_is_that_of_sinc_squared():
    result = compute_encircled_energy(bench_behind_a_rectangle(8.0, 4.0).state())
    line = (np.arange(1200) + 0.5) * 0.04 / 1200  # mm, one quarter of the image
    x, y = np.meshgrid(line, line)
    scale = 1.0 / (WAVELENGTH_MM * FOCAL_LENGTH_MM)
    psf = (np.sinc(8.0 * x * scale) * np.sinc(4.0 * y * scale)) ** 2
    light = 4.0 * psf * 32.0 * scale**2 * (line[1] - line[0]) ** 2
    radii_mm = np.array([0.004, 0.006, 0.008, 0.015, 0.03])
    expected = [light[np.hypot(x, y) <= radius].sum() for radius in radii_mm]

    assert np.interp(radii_mm * 1e3, result.radius_um, result.diffraction) == pytest.approx(
        expected, abs=0.003
    )
    assert np.interp(radii_mm * 1e3, result.radius_um, result.limit) == pytest.approx(
        expected, abs=0.003
    )


def test_the_mtf_is_not_corrected_twice():
    """Its pupil has the rectangle's own edge already (evaluation #312): a triangle."""
    wave = traced(bench_behind_a_rectangle(8.0, 4.0))
    # A corner: a quarter of a cell, and the strips beyond the grid's outer lines.
    assert 0.25 < wave.ray_light.min() / wave.ray_light.max() < 0.45
    assert np.ptp(wave.cosine_amplitude) < 0.01 * wave.cosine_amplitude.max()

    frequencies = np.array([20.0, 40.0, 60.0])
    mtf = bench_behind_a_rectangle(8.0, 4.0).mtf(frequencies=list(frequencies))
    shift = WAVELENGTH_MM * FOCAL_LENGTH_MM * frequencies
    assert mtf.sagittal == pytest.approx(1.0 - shift / 8.0, abs=0.001)
    assert mtf.tangential == pytest.approx(1.0 - shift / 4.0, abs=0.001)


def test_a_round_pupil_keeps_whole_cells():
    _, _, row, column = pupil_grid(PSF_PUPIL_SAMPLES)
    assert side_shares(row, column, PSF_PUPIL_SAMPLES) == pytest.approx(1.0)


def test_the_share_goes_from_half_to_whole_without_a_step_as_a_side_turns_round():
    """A disc cut ever deeper by a straight edge along the top: from its rim to its middle."""
    line = np.linspace(-1.0, 1.0, 401)
    shares = []
    for cut in np.linspace(0.0, 1.0, 60):
        rows = np.linspace(-1.0, cut, 401)
        x, y = np.meshgrid(line, rows)
        row, column = np.nonzero(x**2 + y**2 <= 1.0 + 1e-12)
        shares.append(side_shares(row, column, 401)[row == 400][0])
    assert shares[-1] == pytest.approx(1.0) and shares[0] == pytest.approx(0.5, abs=0.001)
    assert np.all(np.diff(shares) >= -1e-3)
