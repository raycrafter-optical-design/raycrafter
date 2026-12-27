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
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.pupil_quadrature import (
    QUADRATURE_RINGS,
    QUADRATURE_SPOKES,
    polar_jacobian,
    polar_nodes,
)
from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.wavefront import (
    SWEEP_PUPIL_SAMPLES,
    pupil_grid,
    trace_wavefronts,
    with_quadrature,
)
from raycrafter.core.wavefront_results import compute_wavefront_vs_field
from tests.act508 import act508_bench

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
    wavefront.polar_nodes = lambda *_default: polar_nodes(48, 160)
    try:
        (wave,) = trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES, quadrature=True)
    finally:
        wavefront.polar_nodes = original
    return wave.rms_waves


def test_the_jacobian_from_the_points_is_the_analytic_one():
    """J = |d(L, M) / d(x, y)| of a smooth map from the pupil to direction cosines, found from the
    polar points alone (rings by the polynomial through them, round them by their Fourier
    series), is exact to rounding: it weights each point's wave in the Strehl ratio's sum (#571)."""
    x, y, _share = polar_nodes()
    r2 = x**2 + y**2
    a, b, c, d = 1.0, 0.3, 0.5, 0.2
    cosine_l = a * x + b * x * r2
    cosine_m = a * y + c * y * r2 + d * x**2
    l_x, l_y = a + b * r2 + 2 * b * x**2, 2 * b * x * y
    m_x, m_y = 2 * c * x * y + 2 * d * x, a + c * r2 + 2 * c * y**2

    found = polar_jacobian(x, y, cosine_l, cosine_m, QUADRATURE_SPOKES)

    assert found == pytest.approx(np.abs(l_x * m_y - l_y * m_x), rel=1e-9)


def test_the_jacobian_from_the_points_is_not_spoilt_by_rounding_in_the_rays():
    """The polynomial through a diameter's points amplifies noise in the cosines by hundreds, not
    the 1e5 that one through a spoke's does: 1e-9 of noise (an aiming solve's) leaves J good to
    1e-6, and the same holds for denser points, where the spoke's polynomial gave nonsense."""
    rng = np.random.default_rng(0)
    for rings, spokes in ((QUADRATURE_RINGS, QUADRATURE_SPOKES), (24, 72)):
        x, y, _share = polar_nodes(rings, spokes)
        cosine_l = x + 0.3 * x * (x**2 + y**2)
        cosine_m = y + 0.5 * y * (x**2 + y**2)
        exact = polar_jacobian(x, y, cosine_l, cosine_m, spokes)
        noisy = polar_jacobian(
            x,
            y,
            cosine_l + 1e-9 * rng.standard_normal(x.size),
            cosine_m + 1e-9 * rng.standard_normal(x.size),
            spokes,
        )

        assert noisy == pytest.approx(exact, rel=1e-5)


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
    bench = act508_bench()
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


def test_the_sweep_reports_the_quadrature_rms_and_the_psf_keeps_the_grid_for_its_strehl_ratio():
    """The sweep's Strehl ratio is summed over the quadrature too (#571, test_sweep_strehl); the
    PSF's (``Bench.psf``, 65 across) stays on its grid."""
    bench, state, light = _bench_at_a_field()
    reference = _dense_reference(state, light)

    psf = bench.psf()
    sweep = compute_wavefront_vs_field(state, max_angle_deg=3.0, points=2)
    (grid,) = trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES)

    assert psf.rms_wavefront_waves == pytest.approx(reference, rel=1e-5)
    assert sweep.rms_waves[0, 1] == pytest.approx(reference, rel=1e-5)
    assert sweep.strehl[0, 1] != pytest.approx(grid.strehl()[0], abs=1e-3)  # not the grid's
    (psf_grid,) = trace_wavefronts(state, [light], wavefront.PSF_PUPIL_SAMPLES)
    assert psf.strehl == pytest.approx(psf_grid.strehl()[0], rel=1e-9)  # of the grid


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


def test_a_rim_just_inside_the_outer_ring_of_points_still_keeps_its_grid():
    """An iris cutting only the outermost 0.2 % of the beam's radius lets every quadrature ray
    through (the outer ring is at 0.995 of the radius), so it is the grid's cut rays, not the
    quadrature's, that keep the pupil on its grid and edge rays."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(50.0, 100.0)
    bench.set_field(0, diameter_mm=10.0)
    bench.add_aperture(95.0, diameter_mm=9.98)
    bench.set_image_z(152.0)
    state = bench.state()
    light = state.selected_field

    (wave,) = trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES, quadrature=True)

    assert np.hypot(*polar_nodes()[:2]).max() < 0.998
    assert wave.some_rays_cut
    assert wave.quadrature is None


def test_the_quadrature_points_of_a_collimated_output_are_against_a_plane_wave_too():
    """A weak lens leaves a collimated output, which the sweep compares with a plane wave, tilt
    taken out in the pupil coordinates. Its quadrature must share that frame: on and off the
    axis it gives the RMS of a grid of 513 across against the plane wave, to that grid's own
    shortfall (0.03 %)."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(10000.0, 100.0)
    bench.set_field(0, diameter_mm=4.0, wavelength_nm=WAVELENGTH_NM)
    state = bench.state()

    sweep = compute_wavefront_vs_field(state, max_angle_deg=3.0, points=2)

    assert sweep.collimated
    for column, angle in enumerate(sweep.angles_deg):
        light = swung_to_angle(state, state.selected_field, angle)
        (fine_grid,) = trace_wavefronts(state, [light], 513)
        expected = fine_grid.against_plane_wave().rms_waves
        assert sweep.rms_waves[0, column] == pytest.approx(expected, rel=5e-4)


def test_the_gui_path_stays_within_its_time_budget(monkeypatch, capsys):
    """The quadrature is a few hundred rays traced once for all the fields, fewer than the grid
    of 33 across it sits beside: the sweep the window draws is not slowed to speak of.

    What is asserted is the cost in traces and rays, which does not depend on the machine or its
    load; the times are printed (as ``test_evaluation_plane`` prints the redraw's), not asserted,
    so that a busy machine cannot fail the test by chance."""
    bench, state, _light = _bench_at_a_field()
    angles = 11
    traced = []
    original_trace = wavefront._trace_lights

    def counting_trace(state, optic, lights, grid_x, *args, **kwargs):
        traced.append((len(lights), grid_x.size))
        return original_trace(state, optic, lights, grid_x, *args, **kwargs)

    monkeypatch.setattr(wavefront, "_trace_lights", counting_trace)
    start = time.perf_counter()
    compute_wavefront_vs_field(state, max_angle_deg=3.0, points=angles)
    with_it_s = time.perf_counter() - start
    monkeypatch.setattr(wavefront, "with_quadrature", lambda _state, _lights, waves: waves)
    start = time.perf_counter()
    compute_wavefront_vs_field(state, max_angle_deg=3.0, points=angles)
    without_s = time.perf_counter() - start

    grid_rays = pupil_grid(SWEEP_PUPIL_SAMPLES)[0].size
    quadrature_rays = QUADRATURE_RINGS * QUADRATURE_SPOKES
    # One trace of the grid for all the angles, then one of the quadrature points for all of them.
    assert traced[:2] == [(angles, grid_rays), (angles, quadrature_rays)]
    assert quadrature_rays < grid_rays
    with capsys.disabled():
        print(
            f"\nsweep of {angles} angles: {without_s:.3f} s on the grid alone, "
            f"{with_it_s:.3f} s with the quadrature"
        )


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


def test_a_wavefront_that_jumps_keeps_its_grid_in_with_quadrature():
    """``with_quadrature`` itself leaves a wave that jumps from ray to ray on its grid."""
    _bench, state, light = _bench_at_a_field()
    (wave,) = trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES)
    wave.phase_mm = wave.phase_mm + 500.0 * WAVELENGTH_NM * 1e-6 * (wave.pupil_x > 0.9)

    assert not wave.some_rays_cut and not wave.has_no_jumps
    assert with_quadrature(state, [light], [wave])[0].quadrature is None
