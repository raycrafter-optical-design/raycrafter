"""The Strehl ratio of a cut pupil in the field sweep is converged (evaluation #275).

The sweep summed a cut pupil over its grid of 33 rays across, each counted whole or not at all:
0.3893 for evaluation's objective_olympus_xlumplfln20xw at 0.66 mm, where the converged value is
0.381. It now sums the points along spokes that end at the edge of the light, which it traces for
the RMS wavefront anyway (``cut_pupil_quadrature``). The uncut pupil's: ``test_sweep_strehl``.
"""

from dataclasses import replace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core.cut_pupil_quadrature import (
    CUT_RINGS,
    CUT_SPOKES,
    lit_nodes,
    with_cut_quadrature,
)
from raycrafter.core.pupil_quadrature import fitted_jacobian, largest_step_between_stretches
from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.tolerancing import evaluate_build, field_grid
from raycrafter.core.wavefront import SWEEP_PUPIL_SAMPLES, pupil_grid, trace_wavefronts
from raycrafter.core.wavefront_results import compute_wavefront_vs_field
from tests.act508 import act508_bench

REFERENCE_SAMPLES = 257  # rays across the grid that is the converged reference
TOLERANCE = 5e-4  # of a Strehl ratio
WAVELENGTH_NM = 500.0
APERTURE = 0.05  # the optical direction cosine at the pupil's rim


def _grid_strehl(state, samples_across: int) -> float:
    """The selected field's PSF peak summed over a grid of rays: no quadrature."""
    (wave,) = trace_wavefronts(state, [state.selected_field], samples_across)
    return wave.strehl()[0]


def _swept_strehl(state) -> float:
    """The selected field's Strehl ratio in the sweep over field angle."""
    angle_deg = abs(state.selected_field.angle_deg)
    sweep = compute_wavefront_vs_field(state, max_angle_deg=max(angle_deg, 1.0), points=2)
    assert sweep.vignetted[0, 1 if angle_deg else 0]
    return sweep.strehl[0, 1 if angle_deg else 0]


def _ring_wave(inner: float, outer: float, error_waves, spread: float) -> PupilWave:
    """A wave whose light is the ring from ``inner`` to ``outer`` of the pupil, on the grid and at
    the points of ``lit_nodes``: the wavefront error ``error_waves(x, y)`` and direction cosines
    APERTURE (1 + spread r^2) times the pupil point."""

    def is_lit(x, y):
        radius = np.hypot(x, y)
        return (radius >= inner) & (radius <= outer + 1e-9)

    def rays(x, y):
        stretch = APERTURE * (1.0 + spread * (x**2 + y**2))
        return dict(
            phase_mm=WAVELENGTH_NM * 1e-6 * error_waves(x, y),
            cosine_l=stretch * x,
            cosine_m=stretch * y,
            pupil_x=x,
            pupil_y=y,
            amplitude=np.ones_like(x),
            image_mm=np.zeros((x.size, 2)),
        )

    grid_x, grid_y, row, column = pupil_grid(SWEEP_PUPIL_SAMPLES)
    lit = is_lit(grid_x, grid_y)
    x, y, share = lit_nodes(is_lit, np.zeros(2), np.full(2, outer))
    number = np.arange(x.size)
    return PupilWave(
        WAVELENGTH_NM,
        **rays(grid_x[lit], grid_y[lit]),
        row=row[lit],
        column=column[lit],
        spot_rms_mm=1e-3,
        chief_point_mm=(0.0, 0.0),
        quadrature=PupilWave(WAVELENGTH_NM, **rays(x, y), row=number, column=number),
        quadrature_share=share,
        quadrature_per_stretch=CUT_RINGS,
    )


@pytest.mark.parametrize(("inner", "outer"), [(0.0, 0.83), (0.35, 1.0)])
def test_the_points_of_a_ring_give_the_strehl_ratio_in_closed_form(inner, outer):
    """Balanced spherical aberration and an uneven spread of the cosines (J from the fit), over a
    ring of the pupil: |sum sqrt(J) exp(2 pi i W)|^2 / (sum sqrt(J))^2 over u = r^2."""
    spherical_waves, spread = 1.5, 0.3
    wave = _ring_wave(
        inner,
        outer,
        lambda x, y: spherical_waves * ((x**2 + y**2) ** 2 - (x**2 + y**2)),
        spread,
    )
    u, weight = np.polynomial.legendre.leggauss(400)
    u = inner**2 + (outer**2 - inner**2) * (u + 1.0) / 2.0
    weight = weight * np.sqrt((1.0 + spread * u) * (1.0 + 3.0 * spread * u))
    phase = np.exp(2j * np.pi * spherical_waves * (u**2 - u))
    closed_form = abs(np.sum(weight * phase)) ** 2 / np.sum(weight) ** 2

    assert 0.4 < closed_form < 0.8
    assert wave.can_sum_strehl_over_quadrature
    # An edge is placed to 1/16000 of a spoke
    assert wave.strehl(over_quadrature=True)[0] == pytest.approx(closed_form, abs=1e-4)


def test_the_fit_gives_the_jacobian_of_a_smooth_map_at_points_in_any_layout():
    """Over a slit ten times as high as it is wide, the light's box: J up to a factor."""
    x, y = (each.ravel() for each in np.meshgrid(np.linspace(0.3, 0.4, 15), np.linspace(-1, 1, 25)))
    first, second = x * (1.0 + 0.3 * y**2), y + 0.2 * x * y + 0.1 * y**3
    exact = (1.0 + 0.3 * y**2) * (1.0 + 0.2 * x + 0.3 * y**2) - 0.6 * x * y * 0.2 * y

    found = fitted_jacobian(x, y, first, second)

    assert found / found.mean() == pytest.approx(exact / exact.mean(), rel=1e-7)


def test_a_step_is_between_neighbours_only():
    """Two spokes' stretches side by side, and a third across an obstruction from them. A ray
    that did not arrive leaves a gap, and nothing is taken across it."""
    radius = np.linspace(0.1, 1.0, 4)
    x, y = np.tile(radius, 3), np.repeat([0.0, 0.1, 5.0], 4)
    values = np.array([0.0, 0.1, 0.2, 0.3, 0.2, 0.3, 0.4, 0.5, 9.0, 9.0, 9.0, 9.0])
    place = np.arange(12)

    assert largest_step_between_stretches(values, x, y, place, 4) == pytest.approx(0.2)
    values[1] = 3.0
    assert largest_step_between_stretches(values, x, y, place, 4) == pytest.approx(3.0)
    kept = place != 1
    found = largest_step_between_stretches(values[kept], x[kept], y[kept], place[kept], 4)
    assert found == pytest.approx(0.2)


@pytest.mark.parametrize(
    ("iris_z_mm", "iris_mm", "beam_mm", "angle_deg"),
    [(20.0, 14.0, 20.0, 2.0), (60.0, 12.0, 14.0, 3.0), (60.0, 10.0, 14.0, 3.0)],
)
def test_a_beam_cut_off_centre_has_its_converged_strehl_ratio_in_the_sweep(
    iris_z_mm, iris_mm, beam_mm, angle_deg
):
    """An iris in front of the lens cuts more of one side of a beam at an angle, as the rims in
    evaluation's Olympus objectives do."""
    bench = act508_bench()
    bench.autofocus()
    bench.set_field(0, diameter_mm=beam_mm, angle_deg=angle_deg)
    bench.add_aperture(iris_z_mm, diameter_mm=iris_mm)
    state = bench.state()

    converged = _grid_strehl(state, REFERENCE_SAMPLES)

    assert 0.05 < converged < 0.9
    assert _swept_strehl(state) == pytest.approx(converged, abs=TOLERANCE)
    assert abs(_grid_strehl(state, SWEEP_PUPIL_SAMPLES) - converged) > 0.003  # what it was


@pytest.mark.parametrize("vane_count", [3, 4])
def test_spider_vanes_leave_the_converged_strehl_ratio_at_any_angle(vane_count):
    """Vanes 1 % as wide as the pupil fall between spokes 2.5 degrees apart, or on them, by the
    angle they stand at. The reference is ten times as many spokes: a grid of 257 rays puts two or
    three across a vane."""

    def strehl(state, spokes: int) -> float:
        light = state.selected_field
        waves = trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES)
        (wave,) = with_cut_quadrature(state, [light], waves, vaned_spokes=spokes)
        assert wave.can_sum_strehl_over_quadrature
        return wave.strehl(over_quadrature=True)[0]

    now, reference, few = [], [], []
    for vane_angle_deg in (0.0, 20.0, 45.0):
        bench = act508_bench()
        bench.autofocus()
        bench.set_field(0, diameter_mm=20.0, angle_deg=2.0)
        bench.insert_obstruction(
            70.0,
            diameter_mm=5.0,
            vane_count=vane_count,
            vane_width_mm=0.2,
            vane_angle_deg=vane_angle_deg,
        )
        state = bench.state()
        now.append(_swept_strehl(state))
        reference.append(strehl(state, 4609))
        few.append(strehl(state, CUT_SPOKES))

    assert 0.1 < min(reference) < max(reference) < 0.9
    assert now == pytest.approx(reference, abs=1e-3)
    # The spokes of a pupil without vanes are not enough
    assert np.abs(np.subtract(few, reference)).max() > np.abs(np.subtract(now, reference)).max()


def test_an_uncut_pupil_keeps_its_polar_points():
    """The cut pupil's points change nothing for a pupil no rim cuts."""
    bench = act508_bench()
    bench.autofocus()
    bench.set_field(0, angle_deg=4.0)
    state = bench.state()
    light = state.selected_field
    waves = trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES, quadrature=True)
    before = waves[0].strehl(over_quadrature=True)

    (wave,) = with_cut_quadrature(state, [light], waves)
    sweep = compute_wavefront_vs_field(state, max_angle_deg=4.0, points=2)

    assert wave.quadrature_spokes and not wave.quadrature_per_stretch
    assert wave.strehl(over_quadrature=True) == before
    assert not sweep.vignetted.any()
    assert sweep.strehl[0, 1] == pytest.approx(before[0], abs=1e-12)


def test_a_cut_wavefront_too_steep_for_the_points_keeps_the_grid():
    """Defocus of 4 waves at the rim steps by about 0.7 wave along a spoke."""
    steep = _ring_wave(0.0, 0.9, lambda x, y: 4.0 * (x**2 + y**2), 0.0)

    assert not steep.can_sum_strehl_over_quadrature
    assert steep.strehl(over_quadrature=True) == steep.strehl()


@pytest.mark.parametrize("iris_mm", [40.0, 14.0])
def test_a_builds_strehl_ratios_are_converged(iris_mm):
    """Tolerancing counts an uncut pupil (the 40 mm iris) and a cut one as the sweep does. It
    kept the grid of 33 across for both."""
    bench = act508_bench()
    bench.set_field(0, diameter_mm=20.0, angle_deg=2.0)
    bench.autofocus()
    bench.add_aperture(20.0, diameter_mm=iris_mm)
    state = bench.state()
    grid = field_grid(state)

    build = evaluate_build(state, grid, {})

    refocused = replace(state, image_z=build.image_z_mm)
    converged = [
        wave.strehl()[0] for wave in trace_wavefronts(refocused, grid.lights[:5], REFERENCE_SAMPLES)
    ]
    coarse = [
        wave.strehl()[0]
        for wave in trace_wavefronts(refocused, grid.lights[:5], SWEEP_PUPIL_SAMPLES)
    ]
    assert build.vignetted == (iris_mm < 20.0)
    assert build.strehl[:5] == pytest.approx(converged, abs=8e-4)  # the grid is 5e-4 off itself
    assert np.abs(np.subtract(coarse, converged)).max() > 3 * TOLERANCE  # what it was


def test_points_traced_again_with_the_plane_moved_keep_their_places():
    """Rays stopped by vanes too thin for the search along the spokes (0.1 mm, off centre) leave gaps among the points. A refocused build traces the ones that
    arrived again: each must keep its place, or the ends of two stretches count as neighbours and
    the wavefront looks too steep for the points."""
    bench = act508_bench()
    bench.autofocus()
    bench.set_field(0, diameter_mm=20.0, angle_deg=2.0)
    bench.insert_obstruction(
        70.0, diameter_mm=2.0, centre_x_mm=4.0, vane_count=4, vane_width_mm=0.1
    )
    state = bench.state()
    light = state.selected_field
    waves = [trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES) for _ in range(2)]

    (first,) = with_cut_quadrature(state, [light], waves[0])
    (again,) = with_cut_quadrature(state, [light], waves[1], earlier=[first])

    assert first.quadrature.row.max() >= first.quadrature.row.size  # some were stopped
    assert np.array_equal(again.quadrature.row, first.quadrature.row)
    assert again.strehl(over_quadrature=True) == first.strehl(over_quadrature=True)
