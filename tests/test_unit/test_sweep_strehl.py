"""The Strehl ratio of the field sweep is converged (#571, evaluation #275).

The sweep traced 33 rays across the pupil and read the Strehl ratio off that grid: 0.2036 for
evaluation's keplerian_telescope_no_eye on the axis, where the converged value is 0.2080 (257
across: 0.2077, 513: 0.2080). The grid is short of the pupil's edge (a staircase) and the
trapezoid rule's error falls only as one over the rays across. The sweep now sums the PSF's peak
over the polar quadrature points it already traces for the RMS wavefront (#271), 432 rays, where
the wavefront is not too steep for them.
"""

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.model import DEFAULT_LENS_PART
from raycrafter.core.wavefront import SWEEP_PUPIL_SAMPLES, trace_wavefronts
from raycrafter.core.wavefront_results import compute_wavefront_vs_field
from raycrafter.lenscatalog import thorlabs
from tests.act508 import act508_bench

# The converged reference is the grid of this many rays across: 0.0001 short of converged here.
REFERENCE_SAMPLES = 513
TOLERANCE = 5e-4  # of a Strehl ratio, the issue's


def _converged_strehl(state, light, collimated: bool = False) -> float:
    """The PSF's peak summed over a grid of ``REFERENCE_SAMPLES`` across: no quadrature."""
    (wave,) = trace_wavefronts(state, [light], REFERENCE_SAMPLES)
    return (wave.against_plane_wave() if collimated else wave).strehl()[0]


def _grid_strehl(state, light, collimated: bool = False) -> float:
    """What the sweep gave: the same peak summed over the grid of 33 across."""
    (wave,) = trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES)
    return (wave.against_plane_wave() if collimated else wave).strehl()[0]


def test_a_lens_with_a_quarter_wave_rms_has_its_converged_strehl_ratio_in_the_sweep():
    """The default lens at 4 degrees: 0.23 waves RMS (about a wave peak to valley), Strehl ratio
    0.170. The grid of 33 across gave 0.1744, 0.004 above the converged value."""
    bench = act508_bench()
    bench.autofocus()
    bench.set_field(0, angle_deg=4.0)
    state = bench.state()
    light = state.selected_field

    sweep = compute_wavefront_vs_field(state, max_angle_deg=4.0, points=2)
    converged = _converged_strehl(state, light)

    assert 0.15 < converged < 0.2
    assert 0.2 < sweep.rms_waves[0, 1] < 0.3
    assert sweep.strehl[0, 1] == pytest.approx(converged, abs=TOLERANCE)
    assert abs(_grid_strehl(state, light) - converged) > 5 * TOLERANCE  # what it was


def test_an_afocal_pair_with_a_wave_of_aberration_has_its_converged_strehl_ratio_in_the_sweep():
    """Two lenses leave a collimated output, which the sweep compares with a plane wave as
    evaluation's keplerian_telescope_no_eye is. On the axis and at 2 degrees, 7 mm of beam."""
    bench = Bench(empty=True)
    bench.add_lens(DEFAULT_LENS_PART, front_z_mm=100.0, vendor=thorlabs.VENDOR_NAME)
    bench.add_lens(DEFAULT_LENS_PART, front_z_mm=500.0, vendor=thorlabs.VENDOR_NAME)
    bench.flip_lens(1)
    bench.set_field(0, diameter_mm=7.0)
    state = bench.state()

    sweep = compute_wavefront_vs_field(state, max_angle_deg=2.0, points=2)

    assert sweep.collimated
    for column, angle in enumerate(sweep.angles_deg):
        light = swung_to_angle(state, state.selected_field, angle)
        converged = _converged_strehl(state, light, collimated=True)
        assert 0.05 < converged < 0.3
        assert sweep.strehl[0, column] == pytest.approx(converged, abs=TOLERANCE)
    assert abs(_grid_strehl(state, light, collimated=True) - converged) > 0.002  # what it was


def test_a_gaussian_beam_has_its_converged_strehl_ratio_in_the_sweep():
    """Each point counts by its amplitude, as each ray of the grid does (#244)."""
    bench = act508_bench()
    bench.autofocus()
    bench.set_beam_profile("gaussian")
    bench.set_field(0, angle_deg=4.0)
    state = bench.state()

    sweep = compute_wavefront_vs_field(state, max_angle_deg=4.0, points=2)
    converged = _converged_strehl(state, state.selected_field)

    assert sweep.strehl[0, 1] == pytest.approx(converged, abs=TOLERANCE)


def test_a_wavefront_too_steep_for_the_points_keeps_the_grid():
    """The sum over 432 points aliases where the wavefront changes by about half a wave between
    neighbouring points (the keplerian_telescope at 0.75 degrees, 2.3 RMS waves: 0.07 against
    0.03); there the grid of 33 across is the better sum, and is used."""
    bench = act508_bench()
    bench.autofocus()
    bench.set_field(0, angle_deg=15.0)
    state = bench.state()
    light = state.selected_field
    (wave,) = trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES, quadrature=True)

    assert wave.quadrature is not None
    assert not wave.can_sum_strehl_over_quadrature
    assert wave.strehl(over_quadrature=True)[0] == wave.strehl()[0]

    sweep = compute_wavefront_vs_field(state, max_angle_deg=15.0, points=2)
    reference = _converged_strehl(state, light)
    assert np.isfinite(reference)
    assert sweep.strehl[0, 1] == pytest.approx(reference, abs=0.005)


def test_a_pupil_cut_by_a_rim_keeps_the_grid_for_its_strehl_ratio():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(50.0, 100.0)
    bench.set_field(0, diameter_mm=10.0)
    bench.add_aperture(95.0, diameter_mm=3.0)
    bench.set_image_z(152.0)
    state = bench.state()
    (wave,) = trace_wavefronts(state, [state.selected_field], SWEEP_PUPIL_SAMPLES, quadrature=True)

    assert wave.quadrature is None
    assert not wave.can_sum_strehl_over_quadrature
    assert wave.strehl(over_quadrature=True) == wave.strehl()
