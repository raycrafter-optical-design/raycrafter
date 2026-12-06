"""The RMS wavefront of an uncut pupil, integrated over polar Gauss-Legendre points (#271).

Summed over the PSF's square grid the RMS was 1 % short at 33 rays across and 0.15 % at 129,
falling as one over the square of the rays across, on every smooth wavefront. The quadrature of
``raycrafter.core.pupil_quadrature`` gets it to better than 0.001 % from a few hundred rays.
"""

import time

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import wavefront
from raycrafter.core.pupil_quadrature import QUADRATURE_RINGS, QUADRATURE_SPOKES, polar_nodes
from raycrafter.core.wavefront import (
    SWEEP_PUPIL_SAMPLES,
    PupilWave,
    compute_wavefront_vs_field,
    pupil_grid,
    trace_wavefronts,
    with_quadrature,
)

WAVELENGTH_NM = 587.6
SPHERICAL_WAVES = 2.0  # W040 of the synthetic wavefronts
# A pure spherical aberration A r^4 has the mean of r^4 = A / 3 and of r^8 = A^2 / 5, so its
# variance over a filled circle is A^2 (1 / 5 - 1 / 9) = 4 A^2 / 45. Tilt and piston are even
# and odd in the pupil and take nothing of it.
SPHERICAL_RMS_WAVES = SPHERICAL_WAVES * np.sqrt(4.0 / 45.0)


def _spherical_wave(x: np.ndarray, y: np.ndarray, amplitude: np.ndarray | None = None):
    """A wave whose phase is pure spherical aberration (W040 = SPHERICAL_WAVES) at the pupil
    points x, y, with tilt taken in the pupil coordinates."""
    wavelength_mm = WAVELENGTH_NM * 1e-6
    return PupilWave(
        WAVELENGTH_NM,
        phase_mm=SPHERICAL_WAVES * wavelength_mm * (x**2 + y**2) ** 2,
        cosine_l=x,
        cosine_m=y,
        pupil_x=x,
        pupil_y=y,
        amplitude=np.ones_like(x) if amplitude is None else amplitude,
        tilt_in_pupil=True,
    )


def _dense_reference(state, light) -> float:
    """The RMS from far more points than the quadrature needs: its converged value."""
    original = wavefront.polar_nodes
    wavefront.polar_nodes = lambda: polar_nodes(48, 160)
    try:
        (wave,) = trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES, quadrature=True)
    finally:
        wavefront.polar_nodes = original
    return wave.rms_waves


def test_the_points_cover_the_unit_disc_and_their_shares_add_up_to_one():
    x, y, share = polar_nodes()

    assert x.size == QUADRATURE_RINGS * QUADRATURE_SPOKES
    assert np.all(x**2 + y**2 < 1.0)
    assert share.sum() == pytest.approx(1.0, abs=1e-14)
    # The mean of r^2 over a disc is 1 / 2, of x^2 y^2 it is 1 / 24, and of x^3 y it is 0.
    assert np.sum(share * (x**2 + y**2)) == pytest.approx(0.5, abs=1e-14)
    assert np.sum(share * x**2 * y**2) == pytest.approx(1.0 / 24.0, abs=1e-14)
    assert np.sum(share * x**3 * y) == pytest.approx(0.0, abs=1e-14)


def test_pure_spherical_aberration_has_its_analytic_rms_from_the_quadrature_not_the_grid():
    grid_x, grid_y, *_ = pupil_grid(SWEEP_PUPIL_SAMPLES)
    wave = _spherical_wave(grid_x, grid_y)
    on_grid = wave.rms_waves
    x, y, share = polar_nodes()
    wave.quadrature, wave.quadrature_share = _spherical_wave(x, y), share

    assert abs(on_grid / SPHERICAL_RMS_WAVES - 1.0) > 0.003  # what the grid gave
    assert wave.rms_waves == pytest.approx(SPHERICAL_RMS_WAVES, rel=1e-9)


def test_the_quadrature_counts_each_ray_by_its_amplitude_as_zemaxs_rms_wavefront_does():
    """#244: a ray's weight in the RMS is its amplitude. With the amplitude 1 - r^2 / 2, the mean
    and variance of r^4 are those of the weight (1 - u / 2) du over u = r^2 from 0 to 1."""
    x, y, share = polar_nodes()
    amplitude = 1.0 - 0.5 * (x**2 + y**2)
    u = np.linspace(0.0, 1.0, 2_000_001)
    weight = 1.0 - 0.5 * u
    total = np.trapezoid(weight, u)
    mean = np.trapezoid(weight * u**2, u) / total
    spread = np.sqrt(np.trapezoid(weight * u**4, u) / total - mean**2)
    wave = _spherical_wave(x, y, amplitude)
    wave.quadrature, wave.quadrature_share = _spherical_wave(x, y, amplitude), share

    # Piston only is taken away by the analytic number; r^4 is orthogonal to a tilt, which is odd.
    # The fit removes a plane, and the plane's tilt terms vanish by symmetry.
    assert wave.rms_waves == pytest.approx(SPHERICAL_WAVES * spread, rel=1e-6)


def _bench_at_a_field() -> tuple[Bench, object, object]:
    bench = Bench()
    bench.autofocus()
    bench.set_field(0, angle_deg=3.0)
    state = bench.state()
    return bench, state, state.selected_field


def test_a_real_lens_has_the_converged_rms_wavefront_at_the_default_sweep_sampling():
    """The default lens at 3 degrees: 33 across was 1 % short; now within 0.001 % of the RMS
    from 48 rings and 160 spokes, and within 0.05 % of the grid of 513 across."""
    _bench, state, light = _bench_at_a_field()
    (grid,) = trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES)
    (fine_grid,) = trace_wavefronts(state, [light], 513)
    (quadrature,) = trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES, quadrature=True)

    reference = _dense_reference(state, light)

    assert not grid.some_rays_cut
    assert quadrature.quadrature is not None
    assert quadrature.rms_waves == pytest.approx(reference, rel=1e-5)
    assert quadrature.rms_waves == pytest.approx(fine_grid.rms_waves, rel=5e-4)
    assert abs(grid.rms_waves / reference - 1.0) > 0.003


def test_the_sweep_and_the_psf_report_the_quadrature_rms_but_keep_the_grid_for_the_strehl_ratio():
    bench, state, light = _bench_at_a_field()
    reference = _dense_reference(state, light)

    psf = bench.psf()
    sweep = compute_wavefront_vs_field(state, max_angle_deg=3.0, points=2)
    (grid,) = trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES)

    assert psf.rms_wavefront_waves == pytest.approx(reference, rel=1e-5)
    assert sweep.rms_waves[0, 1] == pytest.approx(reference, rel=1e-5)
    assert sweep.strehl[0, 1] == pytest.approx(grid.strehl()[0], rel=1e-9)  # of the grid


def test_a_gaussian_beam_keeps_its_amplitude_weighting():
    """#244: the RMS counts each ray by its amplitude; the quadrature carries the same weights
    to the grid of 1025 across, to the grid's own noise (0.01 %)."""
    bench, _state, _light = _bench_at_a_field()
    bench.set_beam_profile("gaussian")
    state = bench.state()
    light = state.selected_field

    (fine_grid,) = trace_wavefronts(state, [light], 1025)
    (quadrature,) = trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES, quadrature=True)

    assert quadrature.quadrature is not None
    assert quadrature.rms_waves == pytest.approx(fine_grid.rms_waves, rel=5e-4)


def test_a_pupil_cut_by_a_rim_keeps_its_grid():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(50.0, 100.0)
    bench.set_field(0, diameter_mm=10.0)
    bench.add_aperture(95.0, diameter_mm=3.0)
    bench.set_image_z(152.0)
    state = bench.state()
    light = state.selected_field

    (wave,) = trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES, quadrature=True)

    assert wave.some_rays_cut
    assert wave.quadrature is None
    assert with_quadrature(state, [light], [wave])[0].quadrature is None


def test_the_quadrature_points_of_a_collimated_output_are_against_a_plane_wave_too():
    """The Keplerian telescope's sweep compares each wave with a plane wave: its quadrature
    must share that frame, or the RMS would be of the tilt fitted in the wrong coordinates."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 100.0)
    bench.add_paraxial_lens(50.0, 250.0)
    bench.set_field(0, diameter_mm=10.0, wavelength_nm=WAVELENGTH_NM)
    state = bench.state()

    sweep = compute_wavefront_vs_field(state, max_angle_deg=2.0, points=3)

    assert sweep.collimated
    assert sweep.rms_waves[0] == pytest.approx(0.0, abs=1e-6)


def test_the_gui_path_stays_within_its_time_budget():
    """The quadrature is a few hundred rays traced once for all the fields, fewer than the grid
    of 33 across it sits beside: the sweep the window draws is not slowed to speak of."""
    assert polar_nodes()[0].size < pupil_grid(SWEEP_PUPIL_SAMPLES)[0].size

    bench, state, _light = _bench_at_a_field()
    original = wavefront.with_quadrature

    def best_of_three(function) -> float:
        wavefront.with_quadrature = function
        try:
            times = []
            for _ in range(3):
                start = time.perf_counter()
                compute_wavefront_vs_field(state, max_angle_deg=3.0, points=11)
                times.append(time.perf_counter() - start)
            return min(times)
        finally:
            wavefront.with_quadrature = original

    without = best_of_three(lambda _state, _lights, waves: waves)
    with_it = best_of_three(original)

    assert with_it < 1.6 * without + 0.05
    start = time.perf_counter()
    bench.psf()
    assert time.perf_counter() - start < 2.0


def test_a_wavefront_that_jumps_from_ray_to_ray_keeps_its_grid():
    """Rays that miss the reference sphere leave steps of hundreds of waves (twinkle_collection,
    4f_scan_system: 5 to 13 RMSs between neighbours); a smooth wavefront steps by under 3."""
    x, y, row, column = pupil_grid(SWEEP_PUPIL_SAMPLES)
    smooth = _spherical_wave(x, y)
    jumpy = _spherical_wave(x, y)
    jumpy.phase_mm = jumpy.phase_mm + 500.0 * WAVELENGTH_NM * 1e-6 * (x > 0.9)
    for wave in (smooth, jumpy):
        wave.row, wave.column = row, column

    assert smooth.has_no_jumps
    assert not jumpy.has_no_jumps
