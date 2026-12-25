"""The PSF, Strehl ratio, MTF and encircled energy where the exit pupil lies close to the focus
(#558), against Fresnel's integral over a disc, with no ray in it.

An evenly lit disc of radius a, its light converging on a point the distance d away, seen on a
plane the distance z away:

- its defocus at the rim is W = a^2 / (2 lambda) (1 / z - 1 / d) waves, and the Strehl ratio
  (sin(pi W) / (pi W))^2,
- its MTF is the disc, with that phase, laid over itself shifted by lambda z f (Goodman).

What the disc is differs between the two kinds of light. The cone of an object point is cut by its
own angle, so it is the light on the lens, wherever the exit pupil lies. A beam is cut where it
starts, so it is the image of that disc: the exit pupil itself, however close to the focus.
"""

import numpy as np
import pytest
from scipy.special import j0

from raycrafter import Bench
from raycrafter.core.encircled_energy import compute_encircled_energy
from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.wavefront import trace_wavefronts
from raycrafter.core.wavefront_results import compute_psf

WAVELENGTH_NM = 587.6
WAVELENGTH_MM = WAVELENGTH_NM * 1e-6
FOCAL_LENGTH_MM = 100.0


def disc_waves(radius_mm: float, focus_mm: float, plane_mm: float) -> float:
    """The defocus at the rim (waves)."""
    return radius_mm**2 / (2.0 * WAVELENGTH_MM) * (1.0 / plane_mm - 1.0 / focus_mm)


def disc_strehl(radius_mm: float, focus_mm: float, plane_mm: float) -> float:
    return float(np.sinc(disc_waves(radius_mm, focus_mm, plane_mm)) ** 2)


def disc_psf(radius_mm: float, focus_mm: float, plane_mm: float, x_mm: np.ndarray) -> np.ndarray:
    """1 at the peak of a perfect one."""
    share = (np.arange(4000) + 0.5) / 4000  # of the disc's area
    height = radius_mm * np.sqrt(share)
    phase = np.exp(2j * np.pi * disc_waves(radius_mm, focus_mm, plane_mm) * share)
    across = 2.0 * np.pi / (WAVELENGTH_MM * abs(plane_mm)) * np.outer(x_mm, height)
    return np.abs(np.mean(phase * j0(across), axis=1)) ** 2


def disc_mtf(
    radius_mm: float, focus_mm: float, plane_mm: float, frequencies: np.ndarray
) -> np.ndarray:
    line = np.linspace(-1.0, 1.0, 801)
    values = []
    for frequency in frequencies:
        half = 0.5 * WAVELENGTH_MM * abs(plane_mm) * frequency / radius_mm
        x, y = np.meshgrid(line, line)
        both = np.hypot(np.abs(x) + half, y) <= 1.0
        # The phases of the two discs differ by W ((x + half)^2 - (x - half)^2) = 4 W half x.
        phase = 8.0 * np.pi * disc_waves(radius_mm, focus_mm, plane_mm) * half * x
        values.append(abs(np.sum(both * np.exp(1j * phase))) / np.sum(np.hypot(x, y) <= 1.0))
    return np.array(values)


def cone_behind_a_window(defocus_mm: float, window_gap_mm: float = 1.0) -> Bench:
    """An object point 200 mm in front of an ideal f = 100 mm lens, NA 0.01, imaged 200 mm behind
    it. The thin window just behind the object is the first element, which the chief rays go
    through the middle of, so the exit pupil is its image: about ``window_gap_mm`` beyond the
    focus. It cuts nothing."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(FOCAL_LENGTH_MM, front_z_mm=300.0)
    bench.set_finite_object()
    bench.lock_source_gap(False)
    bench.set_source_z(100.0)
    bench.add_window(front_z_mm=100.0 + window_gap_mm, diameter_mm=20.0, thickness_mm=0.001)
    bench.set_field(0, height_y_mm=0.0, numerical_aperture=0.01, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(500.0 + defocus_mm)
    return bench


def beam_started_far_in_front(defocus_mm: float) -> Bench:
    """A 2 mm beam that starts 600 mm in front of an ideal f = 100 mm lens. The exit pupil is the
    image of its edge, a disc of radius 0.2 mm 20 mm beyond the focus: 3.4 Fresnel zones."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(FOCAL_LENGTH_MM, front_z_mm=610.0)
    bench.lock_source_gap(False)
    bench.set_source_z(10.0)
    bench.set_field(0, diameter_mm=2.0, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(710.0 + defocus_mm)
    return bench


def traced(bench: Bench) -> PupilWave:
    state = bench.state()
    (wave,) = trace_wavefronts(state, [state.selected_field], 65)
    return wave


# (the bench, and the disc: its radius, its distance to the focus and to the plane)
CASES = {
    "cone, in focus": (lambda: cone_behind_a_window(0.0), 2.0, 200.0, 200.0),
    "cone, beyond focus": (lambda: cone_behind_a_window(6.0), 2.0, 200.0, 206.0),
    "cone, in front of focus": (lambda: cone_behind_a_window(-6.0), 2.0, 200.0, 194.0),
    # The pupil is behind the image, so the disc is seen from the other side.
    "beam, beyond focus": (lambda: beam_started_far_in_front(3.0), 0.2, -20.0, -17.0),
    "beam, in front of focus": (lambda: beam_started_far_in_front(-5.0), 0.2, -20.0, -25.0),
}


@pytest.mark.parametrize("name", CASES)
def test_a_pupil_close_to_the_focus_has_the_exact_psf_strehl_ratio_and_mtf(name):
    """The cones had the Strehl ratio 0.000 at 6 mm from focus where 0.41 is right, and the beams'
    MTF was up to 0.1 off, in the rays' own cosines."""
    make, radius, focus, plane = CASES[name]
    bench = make()
    wave = traced(bench)
    x_mm = np.linspace(0.0, 3.0 * wave.airy_radius_mm, 40)
    cutoff = 2.0 * radius / (WAVELENGTH_MM * abs(plane))
    frequencies = cutoff * np.linspace(0.1, 0.9, 5)

    expected = disc_strehl(radius, focus, plane)
    assert compute_psf(bench.state()).strehl == pytest.approx(expected, abs=0.002)
    psf = wave.intensity(x_mm, np.zeros(1))[0]
    assert psf == pytest.approx(disc_psf(radius, focus, plane, x_mm), abs=0.004)
    mtf = bench.mtf(frequencies=list(frequencies))
    assert mtf.tangential == pytest.approx(disc_mtf(radius, focus, plane, frequencies), abs=0.003)
    assert mtf.sagittal == pytest.approx(mtf.tangential, abs=1e-3)


def test_the_encircled_energy_of_a_cone_does_not_know_where_its_pupil_is():
    near, far = (
        compute_encircled_energy(cone_behind_a_window(6.0, gap).state()) for gap in (1.0, 199.0)
    )
    assert np.interp(near.radius_um, far.radius_um, far.diffraction) == pytest.approx(
        near.diffraction, abs=0.003
    )


def test_the_wavefront_error_keeps_the_exit_pupils_sphere():
    """Zemax's RMS wavefront and OPD are on it, wherever the light is summed from."""
    wave = traced(cone_behind_a_window(6.0))

    assert wave.wavelet_phase_mm.size == wave.phase_mm.size
    assert np.abs(wave.wavelet_phase_mm - wave.phase_mm).max() > 0.5 * WAVELENGTH_MM
    # Seen from the lens the defocus of W waves at the rim is W / sqrt(12) RMS (0.143); on the
    # sphere of the pupil, 1 mm beyond the focus and 5 mm from the plane, it is another number.
    assert wave.rms_waves == pytest.approx(0.030, abs=0.002)


def test_moving_the_image_plane_past_the_pupil_never_switches_the_sphere():
    """The Strehl ratio of the cone falls smoothly from focus through the plane of its pupil."""
    strehl = []
    for defocus_mm in np.arange(0.0, 2.6, 0.25):
        bench = cone_behind_a_window(float(defocus_mm))
        strehl.append(compute_psf(bench.state()).strehl)
        expected = disc_strehl(2.0, 200.0, 200.0 + defocus_mm)
        assert strehl[-1] == pytest.approx(expected, abs=0.002)
    assert strehl == sorted(strehl, reverse=True)


@pytest.mark.parametrize(("defocus_mm", "largest_step"), [(0.0, 1e-4), (1.0, 0.002), (6.0, 0.06)])
def test_the_sphere_changes_with_hardly_a_step_as_the_pupil_leaves_the_focus(
    defocus_mm, largest_step
):
    """The window goes from the object towards the lens, and its image, the pupil, away from the
    focus. Where it is as far beyond the focus as the lens is in front, the pupil's sphere takes
    over. The two put the cone's edge on opposite sides, so the defocus W differs by twice the
    defocus over that distance: nothing in focus, 6 % at 6 mm of 200."""
    from_lens, strehl = [], []
    for gap_mm in (1.0, 40.0, 64.0, 66.0, 67.0, 68.0, 70.0, 90.0):
        bench = cone_behind_a_window(defocus_mm, gap_mm)
        from_lens.append(traced(bench).wavelet_phase_mm.size > 0)
        strehl.append(compute_psf(bench.state()).strehl)
    assert from_lens[0] and not from_lens[-1]
    assert np.abs(np.diff(strehl)).max() < largest_step


def test_with_the_image_on_a_beams_pupil_there_is_no_psf_as_beside_it():
    """The light there is the image of the beam's edge, not a focus. A ray misses the sphere; on
    planes near by its phases are too steep. A PSF popped up on the pupil itself."""
    for defocus_mm in (19.0, 19.9, 20.0, 20.1, 21.0):
        result = compute_psf(beam_started_far_in_front(defocus_mm).state())
        assert result.unavailable_reason and np.isfinite(result.rms_wavefront_waves)


def test_a_window_in_front_of_the_image_is_not_the_lens_the_light_is_summed_from():
    """As a detector's: the Strehl ratio was 0.84 for 0.41, from a sphere 11 mm across."""
    bench = cone_behind_a_window(6.0)
    bench.add_window(front_z_mm=495.0, diameter_mm=20.0, thickness_mm=0.001)

    assert traced(bench).chief.summed_radius_mm == pytest.approx(206.0, abs=0.01)
    assert compute_psf(bench.state()).strehl == pytest.approx(
        disc_strehl(2.0, 200.0, 206.0), abs=0.003
    )


def relay_from_a_small_lens(diameter_mm: float) -> Bench:
    """An object point at the focus of an ideal f = 20 mm lens; 500 mm behind that an ideal
    f = 100 mm lens, and the plane 2 mm beyond its focus. The exit pupil is the image of the first
    lens, 25 mm beyond the focus."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(20.0, front_z_mm=120.0, diameter_mm=diameter_mm)
    bench.add_paraxial_lens(FOCAL_LENGTH_MM, front_z_mm=620.0, diameter_mm=60.0)
    bench.set_finite_object()
    bench.lock_source_gap(False)
    bench.set_source_z(100.0)
    bench.set_field(0, height_y_mm=0.0, numerical_aperture=0.08, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(722.0)
    return bench


def test_a_cone_that_the_first_lens_cuts_is_summed_from_the_image_of_its_rim():
    """The rim is a sharp edge, 2 mm across, and its image the exit pupil, 0.5 mm across. From the
    last lens the PSF was up to 0.09 of its peak off."""
    wave = traced(relay_from_a_small_lens(2.0))
    x_mm = np.linspace(0.0, 3.0 * wave.airy_radius_mm, 40)

    psf = wave.intensity(x_mm, np.zeros(1))[0]

    assert psf == pytest.approx(disc_psf(0.25, -25.0, -23.0, x_mm), abs=0.004)
    # With room to spare the first lens cuts nothing, and the last one's sphere is used.
    whole = traced(relay_from_a_small_lens(20.0))
    assert whole.chief.summed_radius_mm == pytest.approx(102.0, abs=0.01)
