"""How the wavefront's tilt is taken out (#243, #219), against Zemax's RMS wavefront (centroid)
operand: in the rays' direction cosines where there is an image, in normalised pupil coordinates
and against a plane across the chief ray for a collimated output."""

import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core.wavefront import PupilWave, pupil_grid, trace_wavefronts
from tests.whole_glass import open_to_the_rim

WAVELENGTH_NM = 500.0


def keplerian_telescope_no_eye() -> Bench:
    """Evaluation's ``keplerian_telescope_no_eye``: an ACT508-300-A and an AC254-030-A, a 50 mm
    beam at 555 nm collimated in and out."""
    bench = Bench(empty=True)
    bench.add_lens("ACT508-300-A", 60.0)
    bench.add_lens("AC254-030-A", 395.44802452208984)
    open_to_the_rim(bench)
    bench.set_field(0, diameter_mm=50.0, wavelength_nm=555.0, angle_deg=0.0)
    bench.set_image_z(434.62684993237275)
    return bench


def synthetic_wave(phase_waves: np.ndarray, x, y, row, column, cosine_l, **settings) -> PupilWave:
    return PupilWave(
        WAVELENGTH_NM,
        phase_mm=phase_waves * WAVELENGTH_NM * 1e-6,
        cosine_l=cosine_l,
        cosine_m=0.05 * y,
        row=row,
        column=column,
        pupil_x=x,
        pupil_y=y,
        amplitude=np.ones_like(x),
        **settings,
    )


def test_a_collimated_output_has_its_tilt_taken_out_over_the_pupil():
    # A phase that is pure tilt across the pupil, on rays whose cosines are not linear in it (the
    # slope of an aberrated wavefront): nothing is left. A plane fitted in the cosines would leave
    # part of the tilt in.
    x, y, row, column = pupil_grid(65)
    wave = synthetic_wave(3.0 * x, x, y, row, column, 0.05 * (x + 0.5 * x**2), tilt_in_pupil=True)

    assert wave.rms_waves == pytest.approx(0.0, abs=1e-9)
    assert replace(wave, tilt_in_pupil=False).rms_waves > 0.1


def test_with_an_image_the_tilt_is_taken_out_over_the_cosines():
    # The same phase, linear in the cosines instead: moving the reference sphere's centre.
    x, y, row, column = pupil_grid(65)
    cosine_l = 0.05 * (x + 0.5 * x**2)
    wave = synthetic_wave(3.0 * cosine_l / 0.05, x, y, row, column, cosine_l)

    assert wave.rms_waves == pytest.approx(0.0, abs=1e-9)
    assert replace(wave, tilt_in_pupil=True).rms_waves > 0.1


def test_the_collimated_telescope_has_the_rms_wavefront_zemax_gives_off_axis():
    """#219: Zemax's RMS wavefront (centroid) of ``keplerian_telescope_no_eye`` at 0 / 0.75 / 1.2 /
    1.5 degrees is 0.2710 / 2.3187 / 5.7018 / 8.3290 waves (its Detailed Fields and field scan).
    With the plane across the beam's mean direction and the tilt taken out over positions on it,
    RayCrafter gave 2.3440 / 5.7487 / 8.3492 (1.1, 0.8 and 0.2 % high); the mean-direction plane
    with tilt in pupil coordinates 2.3691 / 5.8148 / 8.3922. The rest of the gap is the 129 by 129
    grid, which converges from below (2.3164 at 257)."""
    sweep = keplerian_telescope_no_eye().wavefront_vs_field(0, max_angle_deg=1.5, points=11)

    assert sweep.collimated
    zemax = {0.0: 0.2710, 0.75: 2.3187, 1.2: 5.7018, 1.5: 8.3290}
    for angle, expected in zemax.items():
        found = float(sweep.rms_waves[0, np.argmin(np.abs(sweep.angles_deg - angle))])
        assert found == pytest.approx(expected, rel=0.004), angle


def test_the_rms_wavefront_on_axis_does_not_depend_on_where_the_tilt_is_fitted():
    # On the axis of a rotationally symmetric system the wavefront has no tilt, so the tilt fit
    # removes nothing: the RMS is that of the phases about their mean (Zemax: 0.2710).
    bench = keplerian_telescope_no_eye()
    state = bench.state()
    (wave,) = trace_wavefronts(state, [state.selected_field], 129)
    wave = wave.against_plane_wave()

    weights = wave.amplitude
    about_mean = wave.phase_mm - np.average(wave.phase_mm, weights=weights)
    piston_only = math.sqrt(np.average(about_mean**2, weights=weights)) / wave.wavelength_mm

    assert wave.rms_waves == pytest.approx(piston_only, rel=1e-6)
    assert wave.rms_waves == pytest.approx(0.2710, rel=0.01)


def test_an_asphere_at_one_degree_has_the_rms_wavefront_zemax_gives():
    """#243: a Thorlabs AL7560 with a 60 mm beam at 1 degree (evaluation's ``asphere_AL7560``).
    Zemax's RMS wavefront (centroid) operand is 6.5700 waves; with the tilt taken out in the
    rays' cosines RayCrafter gives 6.5595 (-0.16 %), in pupil coordinates 6.8737 (+4.6 %). The
    operand is not the plane in pupil coordinates that the Zernike listing fits."""
    bench = Bench(empty=True)
    bench.add_lens("AL7560", 100.0)
    bench.set_field(0, diameter_mm=60.0, wavelength_nm=587.6, angle_deg=1.0)
    bench.set_image_z(171.4462429110756)

    assert bench.psf(0).rms_wavefront_waves == pytest.approx(6.5700, rel=0.005)
