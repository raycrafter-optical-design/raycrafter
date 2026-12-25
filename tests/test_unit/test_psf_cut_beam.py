"""The PSF of a beam that a mirror cuts, against Zemax's Huygens PSF and the Huygens integral (#198).

evaluation's ``fold_clipping_mirror`` at 2 degrees: Zemax's Wavefront Map and FFT PSF give a Strehl
ratio of 0.209 and 0.211, its Huygens PSF 0.157, and RayCrafter's sum over the reference sphere
0.242 (0.238 if every ray counts the same, as in Zemax's Huygens PSF, #580). These tests say why
RayCrafter's is not the one to change (see ``agent_docs/analyses.md``): its sum is the Huygens
integral, which Zemax's map and FFT PSF (pupil index linear in the direction cosines) approximate.
"""

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import wavefront
from raycrafter.core.overlays import exit_pupil_distance_mm
from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.wavefront import trace_wavefronts

ZEMAX_HUYGENS_STREHL = 0.157  # 4 um pixels, the exit pupil position reported as +39.06 mm
RIGHT_SPHERE_STREHL = 0.242  # what the sum gives with the sphere the optics have


def clipped_fold_relay() -> Bench:
    """evaluation's ``fold_clipping_mirror`` at 2 degrees: two AC254-100-A, a 4 mm beam at 555 nm,
    and an elliptical fold mirror 40 mm before the second lens that cuts the beam (47 % gets
    through)."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", 100.0)
    bench.add_mirror(
        z_mm=380.0, incidence_deg=45.0, turn_deg=90.0, shape="ellipse",
        diameter_mm=20.0, width_mm=25.4, length_mm=36.0,
    )  # fmt: skip
    bench.add_lens("AC254-100-A", 420.0)
    bench.set_field(0, diameter_mm=4.0, wavelength_nm=555.0, angle_deg=2.0)
    bench.set_image_z(608.4080477468585)
    return bench


def test_a_cut_beams_strehl_ratio_is_what_the_sum_over_the_reference_sphere_gives():
    bench = clipped_fold_relay()

    psf = bench.psf()

    assert psf.fraction_through == pytest.approx(0.475, abs=0.01)  # Zemax: 13274 of 27937 rays
    assert psf.strehl == pytest.approx(RIGHT_SPHERE_STREHL, abs=0.004)


def test_the_cut_beams_psf_is_zemaxs_huygens_psf_with_the_sphere_zemax_uses(monkeypatch):
    """Zemax's Huygens PSF sums over the sphere of the opposite sign where it reports a positive
    exit pupil position (evaluation #84), and counts every ray the same (#236). With that sign
    and those weights RayCrafter's Strehl ratio on Zemax's grid is 0.158 (0.157); the sum over the
    rays' own directions gave 0.180. (With its own weights, which conserve energy, 0.151.)"""
    monkeypatch.setattr(PupilWave, "_whole_cell_weights", property(lambda wave: wave.amplitude))
    bench = clipped_fold_relay()
    to_image_mm = exit_pupil_distance_mm(bench.state())
    monkeypatch.setattr(wavefront, "_exit_pupil_to_image_mm", lambda state: -to_image_mm)

    psf = bench.psf(pixel_um=4.0)

    assert psf.strehl_on_grid == pytest.approx(ZEMAX_HUYGENS_STREHL, abs=0.004)


def test_the_psf_of_a_cut_beam_is_the_huygens_integral_over_the_spheres_points():
    """The waves of ``PupilWave.intensity`` (plane waves along the lines from the sphere's points
    to the chief ray's image) add up to what the exact sum of spherical wavelets over those
    points gives, 1/r and all: the Strehl ratio is not a matter of the plane-wave approximation.
    The sum over the rays' own directions is 0.201 here, the rays' tilt being what it is."""
    bench = clipped_fold_relay()
    state = bench.state()
    (wave,) = trace_wavefronts(state, [state.selected_field], 65)
    strehl, (x_mm, y_mm) = wave.strehl()
    wave_number = 2.0 * np.pi / wave.wavelength_mm
    # The sphere's points, from the wavelets' cosines (the image plane is z = 0, the light goes
    # towards +z, and the sphere is centred on the chief ray's image).
    cosines = np.column_stack([wave.wavelet_l, wave.wavelet_m])
    cosine_z = np.sqrt(1.0 - np.sum(cosines**2, axis=1))
    radius_mm = exit_pupil_distance_mm(state) / cosine_z.mean()
    points = -radius_mm * np.column_stack([cosines, cosine_z])
    weights = wave.psf_ray_weights

    def exact(x_mm: float, y_mm: float) -> float:
        distance = np.linalg.norm(points - np.array([x_mm, y_mm, 0.0]), axis=1)
        waves = weights * np.exp(1j * wave_number * (wave.phase_mm + distance - radius_mm))
        return abs(np.sum(waves * radius_mm / distance)) ** 2 / weights.sum() ** 2

    assert exact(x_mm, y_mm) == pytest.approx(strehl, abs=0.002)
    assert exact(x_mm, y_mm + 0.02) == pytest.approx(
        float(wave.intensity(np.array([x_mm]), np.array([y_mm + 0.02]))[0, 0]), abs=0.003
    )
    assert strehl == pytest.approx(RIGHT_SPHERE_STREHL, abs=0.004)
