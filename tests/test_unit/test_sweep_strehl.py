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
from scipy.special import j0

from raycrafter import Bench
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.model import DEFAULT_LENS_PART
from raycrafter.core.pupil_quadrature import QUADRATURE_SPOKES, polar_nodes
from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.wavefront import SWEEP_PUPIL_SAMPLES, pupil_grid, trace_wavefronts
from raycrafter.core.wavefront_results import compute_wavefront_vs_field
from raycrafter.lenscatalog import thorlabs
from tests.act508 import act508_bench

# The converged reference is the grid of this many rays across: 0.0001 short of converged here.
REFERENCE_SAMPLES = 513
TOLERANCE = 5e-4  # of a Strehl ratio, the issue's
WAVELENGTH_NM = 500.0
APERTURE = 0.05  # the optical direction cosine at the pupil's rim
# u = r^2 from 0 to 1 and its weights (sum 1): the closed forms' integrals over the pupil
U, U_WEIGHT = np.polynomial.legendre.leggauss(2000)
U, U_WEIGHT = (U + 1.0) / 2.0, U_WEIGHT / 2.0


def _made_wave(error_waves, spread: float = 0.0, amplitude=None) -> PupilWave:
    """A wave on the grid of 33 across with its polar quadrature points, made by hand: the
    wavefront error ``error_waves(x, y)``, the direction cosines APERTURE (1 + spread r^2) times
    the pupil point (so J = APERTURE^2 (1 + spread u)(1 + 3 spread u), u = r^2) and amplitude
    ``amplitude(u)`` (1 if None)."""

    def rays(x, y):
        squared = x**2 + y**2
        stretch = APERTURE * (1.0 + spread * squared)
        return dict(
            phase_mm=WAVELENGTH_NM * 1e-6 * error_waves(x, y),
            cosine_l=stretch * x,
            cosine_m=stretch * y,
            pupil_x=x,
            pupil_y=y,
            amplitude=np.ones_like(x) if amplitude is None else amplitude(squared),
            image_mm=np.zeros((x.size, 2)),
        )

    x, y, share = polar_nodes()
    grid_x, grid_y, row, column = pupil_grid(SWEEP_PUPIL_SAMPLES)
    return PupilWave(
        WAVELENGTH_NM,
        **rays(grid_x, grid_y),
        row=row,
        column=column,
        spot_rms_mm=1e-3,
        chief_point_mm=(0.0, 0.0),
        quadrature=PupilWave(WAVELENGTH_NM, **rays(x, y)),
        quadrature_share=share,
        quadrature_spokes=QUADRATURE_SPOKES,
    )


def _converged_strehl(state, light, collimated: bool = False) -> float:
    """The PSF's peak summed over a grid of ``REFERENCE_SAMPLES`` across: no quadrature."""
    (wave,) = trace_wavefronts(state, [light], REFERENCE_SAMPLES)
    return (wave.against_plane_wave() if collimated else wave).strehl()[0]


def _grid_strehl(state, light, collimated: bool = False) -> float:
    """What the sweep gave: the same peak summed over the grid of 33 across."""
    (wave,) = trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES)
    return (wave.against_plane_wave() if collimated else wave).strehl()[0]


@pytest.mark.parametrize("defocus_waves", [0.25, 0.5, 1.5])
def test_the_sum_over_the_points_gives_the_strehl_ratio_of_a_defocus_in_closed_form(defocus_waves):
    """A uniform pupil defocused by W (waves at the rim): S = sinc^2(W) = (sin(pi W) / (pi W))^2,
    the peak at the centre for W up to a half; at 1.5 waves (S = 0.045) the brightest point is
    still the centre. The grid of 33 across is 0.007 high at W = 0.5."""
    wave = _made_wave(lambda x, y: defocus_waves * (x**2 + y**2))

    assert wave.can_sum_strehl_over_quadrature
    assert wave.strehl(over_quadrature=True)[0] == pytest.approx(
        np.sinc(defocus_waves) ** 2, abs=1e-6
    )


def test_each_point_counts_by_its_amplitude_and_the_square_root_of_its_jacobian():
    """Spherical aberration balanced by defocus, with cosines that spread unevenly over the pupil
    (J from the points, ``polar_jacobian``) and a Gaussian amplitude: the PSF's peak in closed
    form, |sum A sqrt(J) exp(2 pi i W)|^2 / (sum A sqrt(J))^2 over the pupil (#236)."""
    spherical_waves, spread = 1.5, 0.3

    def amplitude(squared):
        return np.exp(-squared / 0.8)

    wave = _made_wave(
        lambda x, y: spherical_waves * ((x**2 + y**2) ** 2 - (x**2 + y**2)), spread, amplitude
    )
    weight = amplitude(U) * np.sqrt((1.0 + spread * U) * (1.0 + 3.0 * spread * U))
    phase = np.exp(2j * np.pi * spherical_waves * (U**2 - U))
    closed_form = abs(np.sum(U_WEIGHT * weight * phase)) ** 2 / np.sum(U_WEIGHT * weight) ** 2

    assert 0.5 < closed_form < 0.7
    assert wave.can_sum_strehl_over_quadrature
    assert wave.strehl(over_quadrature=True)[0] == pytest.approx(closed_form, abs=1e-6)
    assert abs(wave.strehl()[0] - closed_form) > 0.005  # the grid of 33 across


@pytest.mark.parametrize("coma_waves", [1.0, 4.0])
def test_the_peak_of_a_comatic_image_moves_and_is_still_found_over_the_points(coma_waves):
    """Coma A r^3 cos(angle): the peak moves sideways, by the tilt t that makes the most of
    |integral of J0(2 pi (A r^3 - t r)) over the pupil|^2. At 4 waves the points are 0.39 wave
    apart round the rim, just inside LARGEST_QUADRATURE_STEP_WAVES."""
    wave = _made_wave(lambda x, y: coma_waves * (x**2 + y**2) * x)
    radius = np.sqrt(U)
    closed_form = max(
        abs(np.sum(U_WEIGHT * j0(2.0 * np.pi * (coma_waves * radius**3 - tilt * radius)))) ** 2
        for tilt in np.linspace(0.0, 2.0 * coma_waves, 4001)
    )

    assert wave.can_sum_strehl_over_quadrature
    assert wave.strehl(over_quadrature=True)[0] == pytest.approx(closed_form, abs=1e-5)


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


def test_a_pupil_cut_by_a_rim_keeps_the_grid_until_it_has_points_of_its_own():
    """``with_quadrature`` gives a cut pupil none (``cut_pupil_quadrature`` does)."""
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


def test_on_a_curved_image_the_points_count_as_the_grid_counts_on_its_tangent_plane():
    """On a curved image the grid's rays count by J of their cosines on the image's tangent plane
    at P (#570); the points must too (``ray_cosines``). A perfect f = 50 mm lens, a 40 mm beam at
    20 degrees, a bowl of 60 mm radius through the focus, the bowl moved 5 um back (Strehl ratio
    0.19): J of the cosines along x and y gave 0.0009 less than the grid of 513 across."""
    focal_length_mm, angle_deg, radius_mm = 50.0, 20.0, 60.0
    height_mm = focal_length_mm * np.tan(np.radians(angle_deg))
    sag_mm = height_mm**2 / (radius_mm * (1.0 + np.sqrt(1.0 - height_mm**2 / radius_mm**2)))
    bench = Bench(empty=True)
    bench.add_paraxial_lens(focal_length_mm, front_z_mm=100.0)
    bench.set_field(0, diameter_mm=40.0, angle_deg=angle_deg)
    bench.set_image_radius(radius_mm)
    bench.set_image_z(100.0 + focal_length_mm - sag_mm + 0.005)
    state = bench.state()
    light = swung_to_angle(state, state.selected_field, angle_deg)

    (wave,) = trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES, quadrature=True)
    sweep = compute_wavefront_vs_field(state, max_angle_deg=angle_deg, points=2)
    converged = _converged_strehl(state, light)

    assert wave.tangent is not None and abs(wave.tangent.normal[1]) > 0.2
    assert wave.can_sum_strehl_over_quadrature
    assert 0.1 < converged < 0.3
    assert sweep.strehl[0, 1] == pytest.approx(converged, abs=3e-4)
