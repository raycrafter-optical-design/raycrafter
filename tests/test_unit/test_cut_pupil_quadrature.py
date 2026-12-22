"""The RMS wavefront over a cut pupil, from points along spokes that end at the edge of the light
(#298): a cut of vanishing width moved the sweep's RMS by the whole error of its grid, 1 %."""

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core.cut_pupil_quadrature import lit_nodes, with_cut_quadrature
from raycrafter.core.wavefront import SWEEP_PUPIL_SAMPLES, trace_wavefronts
from raycrafter.core.wavefront_results import compute_wavefront_vs_field
from tests.act508 import act508_bench

WHOLE = np.zeros(2), np.ones(2)  # centre and half width of a box about the whole pupil


def _mean_and_rms(values: np.ndarray, share: np.ndarray) -> tuple[float, float]:
    """The mean of values over the light, and their RMS about it."""
    mean = np.average(values, weights=share)
    return mean, np.sqrt(np.average((values - mean) ** 2, weights=share))


@pytest.mark.parametrize("inner, outer", [(0.0, 1.0), (0.0, 0.9995), (0.0, 0.63), (0.31, 0.87)])
def test_a_round_opening_or_a_ring_has_its_analytic_area_and_spherical_aberration(inner, outer):
    """Over a ring, u = r^2 is spread evenly from inner^2 to outer^2: r^4 = u^2 has the moments
    of a power of u."""

    def is_lit(x, y):
        radius = np.hypot(x, y)
        return (radius <= outer + 1e-9) & (radius >= inner)

    x, y, share = lit_nodes(is_lit, np.zeros(2), np.full(2, outer))
    low, high = inner**2, outer**2
    mean = (high**3 - low**3) / 3.0 / (high - low)
    mean_square = (high**5 - low**5) / 5.0 / (high - low)

    assert share.sum() == pytest.approx(high - low, rel=5e-4)
    rms = _mean_and_rms((x**2 + y**2) ** 2, share)[1]
    assert rms == pytest.approx(np.sqrt(mean_square - mean**2), rel=5e-4)


def test_a_lens_shaped_opening_off_the_middle_agrees_with_its_area_and_a_dense_grid():
    """The part of the pupil left by a second rim as wide as it, 1.2 radii to the side. Two unit
    circles d apart share the area 2 acos(d / 2) - d / 2 sqrt(4 - d^2)."""
    apart = 1.2

    def is_lit(x, y):
        return (np.hypot(x, y) <= 1.0 + 1e-9) & (np.hypot(x - apart, y) <= 1.0)

    half_width = np.array([1.0 - apart / 2.0, np.sqrt(1.0 - (apart / 2.0) ** 2)])
    x, y, share = lit_nodes(is_lit, np.array([apart / 2.0, 0.0]), half_width)
    line = np.linspace(-1.0, 1.0, 3001)
    grid_x, grid_y = (each.ravel() for each in np.meshgrid(line, line))
    lit = is_lit(grid_x, grid_y)

    def bowl(x, y):
        return (x - apart / 2.0) ** 2 + y**2

    area = 2.0 * np.arccos(apart / 2.0) - apart / 2.0 * np.sqrt(4.0 - apart**2)
    expected = np.std(bowl(grid_x[lit], grid_y[lit]))
    assert share.sum() == pytest.approx(area / np.pi, rel=2e-3)
    assert _mean_and_rms(bowl(x, y), share)[1] == pytest.approx(expected, rel=2e-3)


def test_no_light_gives_no_points():
    x, _y, share = lit_nodes(lambda x, y: np.zeros(x.size, dtype=bool), *WHOLE)

    assert x.size == share.size == 0


def _bench_with_iris(diameter_mm: float) -> Bench:
    """The ACT508-200-A with an iris close in front of it, at the focus of its 10 mm beam."""
    bench = act508_bench()
    bench.set_field(0, diameter_mm=30.0)
    bench.autofocus()
    bench.add_aperture(95.0, diameter_mm=diameter_mm)
    return bench


def test_a_sliver_cut_moves_the_sweeps_rms_by_a_sliver():
    """An iris 0.01 % narrower than the beam: the RMS was about 1 % below that of the uncut beam."""
    open_sweep = compute_wavefront_vs_field(_bench_with_iris(40.0).state(), 1.0, points=2)
    cut_sweep = compute_wavefront_vs_field(_bench_with_iris(29.997).state(), 1.0, points=2)

    assert not open_sweep.vignetted.any() and cut_sweep.vignetted.all()
    # An RMS that grows as the fourth power of the opening's radius falls by 0.04 %.
    assert cut_sweep.rms_waves[0, 0] == pytest.approx(open_sweep.rms_waves[0, 0], rel=1e-3)
    assert np.isfinite(cut_sweep.strehl).all()


@pytest.mark.parametrize("diameter_mm", [29.0, 20.0])
def test_the_sweep_of_a_cut_beam_agrees_with_a_far_finer_grid_with_edge_rays(diameter_mm):
    """An independent integral: 257 rays across, linear between them, the edge found
    (``rim_quadrature``)."""
    state = _bench_with_iris(diameter_mm).state()
    (fine,) = trace_wavefronts(state, [state.selected_field], 257, edge_rays=True)
    (grid,) = trace_wavefronts(state, [state.selected_field], SWEEP_PUPIL_SAMPLES)

    sweep = compute_wavefront_vs_field(state, 1.0, points=2)

    assert sweep.rms_waves[0, 0] == pytest.approx(fine.rms_waves, rel=1e-3)
    assert abs(grid.rms_waves / fine.rms_waves - 1.0) > 0.003  # what the sweep gave


def test_autofocus_on_the_wavefront_lands_at_the_best_focus_of_a_cut_beam():
    """A 60 mm beam cut by a 50.8 mm lens, at 2 degrees: at the plane chosen, 129 rays across
    with the edge in its place have under a tenth as
    far left to move as the grid of 33 says (0.3 um against 23)."""
    bench = Bench(empty=True)
    bench.add_lens("LB1630-A", 100.0)
    bench.set_field(0, diameter_mm=60.0, angle_deg=2.0)
    bench.autofocus("wavefront")
    state = bench.state()
    light = state.selected_field

    waves = trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES)
    on_grid_mm = waves[0].best_focus_offset_mm()
    (wave,) = with_cut_quadrature(state, [light], waves)
    (fine,) = trace_wavefronts(state, [light], 257, edge_rays=True)

    assert wave.light_box is not None and wave.quadrature is not None
    assert wave.best_focus_offset_mm() == pytest.approx(0.0, abs=1e-3)
    assert abs(fine.best_focus_offset_mm()) < 0.1 * abs(on_grid_mm)
