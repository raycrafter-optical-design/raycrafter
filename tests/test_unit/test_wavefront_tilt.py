"""How the wavefront's tilt is taken out (#243, #219): in normalised pupil coordinates, as Zemax
does, and for a collimated output against a plane across the chief ray."""

import math
from pathlib import Path

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core.wavefront import PupilWave, pupil_grid, trace_wavefronts

ZMX_DATA = Path(__file__).parent.parent / "data" / "zemax"
WAVELENGTH_NM = 500.0


def keplerian_telescope_no_eye() -> Bench:
    """Evaluation's ``keplerian_telescope_no_eye``: an ACT508-300-A and an AC254-030-A, a 50 mm
    beam at 555 nm collimated in and out."""
    bench = Bench(empty=True)
    bench.add_lens("ACT508-300-A", 60.0)
    bench.add_lens("AC254-030-A", 395.44802452208984)
    bench.set_field(0, diameter_mm=50.0, wavelength_nm=555.0, angle_deg=0.0)
    bench.set_image_z(434.62684993237275)
    return bench


def test_tilt_is_taken_out_over_the_pupil_not_over_the_rays_cosines():
    # A phase that is pure tilt across the pupil, on rays whose cosines are not linear in it (the
    # slope of an aberrated wavefront): nothing is left in Zemax's convention. A plane fitted in
    # the cosines would leave part of the tilt in.
    x, y, row, column = pupil_grid(65)
    tilt_waves = 3.0
    wave = PupilWave(
        WAVELENGTH_NM,
        phase_mm=tilt_waves * WAVELENGTH_NM * 1e-6 * x,
        cosine_l=0.05 * (x + 0.5 * x**2),
        cosine_m=0.05 * y,
        row=row,
        column=column,
        pupil_x=x,
        pupil_y=y,
        amplitude=np.ones_like(x),
    )

    assert wave.rms_waves == pytest.approx(0.0, abs=1e-9)


def test_what_is_left_after_tilt_is_the_same_whatever_the_cosines():
    x, y, row, column = pupil_grid(65)
    defocus_waves = 0.3

    def rms_with_cosines(cosine_l: np.ndarray) -> float:
        phase_waves = defocus_waves * (x**2 + y**2) + 2.0 * x - 1.0 * y
        wave = PupilWave(
            WAVELENGTH_NM,
            phase_mm=phase_waves * WAVELENGTH_NM * 1e-6,
            cosine_l=cosine_l,
            cosine_m=0.05 * y,
            row=row,
            column=column,
            pupil_x=x,
            pupil_y=y,
            amplitude=np.ones_like(x),
        )
        return wave.rms_waves

    assert rms_with_cosines(0.05 * x) == pytest.approx(rms_with_cosines(0.05 * x**3 + 0.01 * y))
    assert rms_with_cosines(0.05 * x) == pytest.approx(defocus_waves / math.sqrt(12), rel=0.02)


def test_the_collimated_telescope_has_the_rms_wavefront_zemax_gives_off_axis():
    """#219: Zemax's RMS wavefront (to the centroid) of ``keplerian_telescope_no_eye`` at 0 / 0.75
    / 1.2 / 1.5 degrees is 0.2710 / 2.3187 / 5.7018 / 8.3290 waves (its Detailed Fields and field
    scan). With the plane across the beam's mean direction and the tilt taken out over positions on
    it, RayCrafter gave 2.3488 / 5.7594 / 8.3647 (1.3, 1.0 and 0.4 % high); the mean-direction plane
    with tilt in pupil coordinates 2.3691 / 5.8148 / 8.3922. The rest of the gap is that of the
    129 by 129 grid, which converges from below (2.3164 at 257)."""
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

    weights = wave.amplitude**2
    about_mean = wave.phase_mm - np.average(wave.phase_mm, weights=weights)
    piston_only = math.sqrt(np.average(about_mean**2, weights=weights)) / wave.wavelength_mm

    assert wave.rms_waves == pytest.approx(piston_only, rel=1e-6)
    assert wave.rms_waves == pytest.approx(0.2710, rel=0.01)


def test_the_clipped_zoom_lens_at_21_6_mm_has_the_rms_wavefront_zemax_gives():
    """#243: US005899585 at 21.6 mm, 47 % of the pupil stopped. Zemax's Wavefront Map (piston and
    tilt removed over the rays that get through) has RMS 2.323 waves. With the tilt fitted in the
    rays' image-space cosines RayCrafter gave 2.457; in pupil coordinates, on the same OPD, 2.328."""
    bench = Bench(empty=True)
    bench.load_zmx(ZMX_DATA / "US005899585_Example01P.zmx")
    state = bench.state()
    index = next(
        number
        for number, light in enumerate(state.fields)
        if light.wavelength_nm == pytest.approx(587.562) and light.angle_deg > 38.0
    )

    rms_waves = bench.psf(index).rms_wavefront_waves

    assert rms_waves == pytest.approx(2.323, abs=0.015)
