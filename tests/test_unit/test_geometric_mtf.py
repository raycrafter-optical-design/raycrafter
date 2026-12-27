"""Tests of the geometric MTF (#551): from where the rays land, against known spots, against the
diffraction MTF where the aberrations are large but still sampled, and given in its place where
they are too large for it."""

import math
from pathlib import Path

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.special import j1

from raycrafter import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import geometric_mtf, mtf
from raycrafter.core.beam_profile import set_beam_profile
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.model import OpticalModel
from raycrafter.core.polychromatic import compute_polychromatic_mtf
from raycrafter.core.wavefront import trace_wavefronts
from raycrafter.core.zmx_import import load_zmx

WAVELENGTH_NM = 587.6
DATA = Path(__file__).parents[1] / "data" / "zemax"


def defocused_lens(beam_diameter_mm: float, defocus_mm: float) -> Bench:
    """A perfect (paraxial) lens of 100 mm focal length, the image plane ``defocus_mm`` beyond its
    focus: every ray lands in proportion to its place in the pupil, so the spot is the beam's
    cross-section scaled, a disc of radius beam radius x defocus / 100 mm."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, front_z_mm=100.0)
    bench.set_field(0, diameter_mm=beam_diameter_mm, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(200.0 + defocus_mm)
    return bench


def oap_at(angle_deg: float):
    """Thorlabs' MPD129-G01 off-axis parabola (its own Zemax file) with its beam at an angle."""
    state = load_zmx(DATA / "thorlabs_MPD129-G01.zmx", OpticalModel(empty=True).catalog).state
    state.fields[0] = swung_to_angle(state, state.fields[0], angle_deg)
    return state


def ideal_curve(frequency: np.ndarray, cutoff: float) -> np.ndarray:
    """The MTF of an aberration-free circular pupil."""
    ratio = np.clip(frequency / cutoff, 0.0, 1.0)
    return (2 / np.pi) * (np.arccos(ratio) - ratio * np.sqrt(1 - ratio**2))


# ------------------------------------------------------------------ against known spots


@pytest.mark.parametrize("defocus_mm", [0.5, 2.0])
def test_a_uniform_disc_of_light_has_the_transfer_of_a_disc(defocus_mm):
    """A disc of radius a, evenly lit: its line-spread function's transform is 2 J1(x) / x,
    x = 2 pi a f. Times the diffraction limit of the open pupil, as the result gives it."""
    state = defocused_lens(10.0, defocus_mm).state()
    radius_mm = 5.0 * defocus_mm / 100.0
    (wave,) = mtf.trace_mtf_waves(state, [state.fields[0]])
    frequency = np.linspace(0.0, 3.0 / radius_mm, 61)
    x = 2.0 * np.pi * radius_mm * frequency
    disc = np.abs(2.0 * j1(x[1:]) / x[1:])
    for axis in (0, 1):
        transfer = geometric_mtf.transfer([wave], frequency, axis)
        assert transfer[0] == pytest.approx(1.0)
        assert transfer[1:] == pytest.approx(disc, abs=0.002)
    assert geometric_mtf.spot_rms_radius_mm([wave]) == pytest.approx(
        radius_mm / math.sqrt(2), rel=1e-3
    )

    result = mtf.compute_mtf(state, geometric=True)
    assert result.geometric and result.notes == [mtf.GEOMETRIC_NOTE]
    # The pupil seen from the image plane, 100 + defocus_mm from the lens (#558).
    cutoff = 2.0 * math.sin(math.atan(5.0 / (100.0 + defocus_mm))) / (WAVELENGTH_NM * 1e-6)
    assert result.limit_tangential == pytest.approx(
        ideal_curve(result.frequency, cutoff), abs=0.005
    )
    x = 2.0 * np.pi * radius_mm * result.frequency[1:]
    expected = np.abs(2.0 * j1(x) / x) * result.limit_tangential[1:]
    assert result.tangential[1:] == pytest.approx(expected, abs=0.002)
    assert result.sagittal[1:] == pytest.approx(expected, abs=0.002)
    # The curves stop where the disc's transfer has faded for good, well short of the cutoff.
    assert 0.6 / radius_mm < result.frequency[-1] < min(8.0 / radius_mm, cutoff)


def test_a_gaussian_beams_spot_counts_each_ray_by_its_light():
    """The defocused Gaussian beam (1/e^2 radius at its edge) lands as a Gaussian disc cut at its
    edge: the transfer is that of exp(-2 r^2) over the unit disc, scaled, integrated here
    independently of the rays."""
    state = defocused_lens(10.0, 1.0).state()
    set_beam_profile(state, "gaussian")
    radius_mm = 0.05
    (wave,) = mtf.trace_mtf_waves(state, [state.fields[0]])
    frequency = np.linspace(0.0, 3.0 / radius_mm, 31)

    nodes, weights = leggauss(200)
    radius, weights = 0.5 * (nodes + 1.0), 0.5 * weights
    angle = np.linspace(0.0, 2.0 * np.pi, 400, endpoint=False)
    r, theta = np.meshgrid(radius, angle)
    light = (weights * radius)[None, :] * np.exp(-2.0 * r**2)
    expected = [
        abs(np.sum(light * np.exp(-2j * np.pi * f * radius_mm * r * np.sin(theta)))) / light.sum()
        for f in frequency
    ]
    assert geometric_mtf.transfer([wave], frequency, 1) == pytest.approx(expected, abs=0.001)


def test_frequencies_beyond_what_the_rays_sample_are_not_given():
    """On a coarse grid the phase f y steps by more than half a cycle between rays at high
    frequencies: those are NaN, and the result says so."""
    state = defocused_lens(10.0, 2.0).state()
    (wave,) = trace_wavefronts(state, [state.fields[0]], 9)
    sampled = geometric_mtf.sampled_frequency(wave, 1)
    # Neighbouring rays land 2 x 0.1 mm / 8 apart: half a cycle at 20 cycles/mm.
    assert sampled == pytest.approx(0.5 / (0.2 / 8), rel=1e-6)
    frequency = np.array([0.0, 0.9 * sampled, 1.1 * sampled])
    transfer = geometric_mtf.transfer([wave], frequency, 1)
    assert np.isfinite(transfer[:2]).all() and np.isnan(transfer[2])

    # The disc's transfer has not faded by then: the curves stop short, a fifth before the
    # frequencies end, and a note says why.
    result = mtf._geometric_result([wave], obstructed=False)
    shown = result.frequency[np.isfinite(result.tangential)]
    assert shown[-1] <= sampled < result.frequency[-1] <= 1.25 * sampled
    assert any("not shown: too few rays" in note for note in result.notes)


# -------------------------------------------------------------- against the diffraction MTF


def check_against_diffraction(state, tolerance: float) -> None:
    """The geometric MTF agrees with the diffraction MTF, which is still sampled, at the
    diffraction MTF's own frequencies out to where the geometric curves end."""
    diffraction = mtf.compute_mtf(state)
    assert not diffraction.geometric and not diffraction.unavailable_reason
    geometric = mtf.compute_mtf(state, geometric=True)
    shown = diffraction.frequency <= geometric.frequency[-1]
    assert shown.sum() >= 6
    (wave,) = mtf.trace_mtf_waves(state, [state.fields[0]])
    for name, axis in (("tangential", 1), ("sagittal", 0)):
        ours = geometric_mtf.transfer([wave], diffraction.frequency[shown], axis)
        ours *= getattr(diffraction, f"limit_{name}")[shown]
        assert ours == pytest.approx(getattr(diffraction, name)[shown], abs=tolerance)


def test_with_many_waves_of_defocus_it_is_the_diffraction_mtf():
    """f/2.5 defocused by 12 waves (3.5 waves RMS): 0.014 apart at most (with a wave or less of
    aberration the geometric MTF is too high, which is why it is not shown by default)."""
    state = defocused_lens(40.0, 0.367).state()
    check_against_diffraction(state, 0.02)


def test_with_many_waves_of_coma_it_is_the_diffraction_mtf():
    """The MPD129-G01 off-axis parabola at 0.25 degrees: 4.1 waves RMS of coma, still sampled by
    the diffraction MTF's rays; 0.012 (tangential) and 0.021 (sagittal) apart at most."""
    check_against_diffraction(oap_at(0.25), 0.025)


# -------------------------------------------------------------- given in the diffraction MTF's place


def test_too_aberrated_for_diffraction_the_geometric_mtf_is_given():
    """A plano-convex lens at f/1.7: its spherical aberration bends the wavefront by 0.7 waves
    between rays, too much for each frequency on its own as well (``shifted_pupil``, #440). The
    geometric MTF is given, and says so."""
    bench = Bench(empty=True)
    bench.add_lens("LA1951-A")
    bench.set_field(0, diameter_mm=15.0, wavelength_nm=550.0)
    bench.autofocus()
    state = bench.state()
    result = mtf.compute_mtf(state)
    assert not result.unavailable_reason and result.geometric
    assert result.notes[0].startswith("Too aberrated for a diffraction MTF (550 nm)")
    for name in ("tangential", "sagittal"):
        curve = getattr(result, name)
        assert curve[0] == pytest.approx(1.0)
        shown = np.isfinite(curve)
        assert curve[shown][-1] < 0.5 * curve[0] and result.frequency[shown][-1] > 10.0
    asked_for = mtf.compute_mtf(state, geometric=True)
    np.testing.assert_array_equal(result.tangential, asked_for.tangential)

    colour = compute_polychromatic_mtf(state)  # one wavelength: the same
    assert colour.geometric
    np.testing.assert_allclose(colour.tangential, result.tangential)


def test_scripts_and_agents_can_ask_for_it():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, front_z_mm=100.0)
    bench.set_field(0, diameter_mm=10.0, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(201.0)
    assert not bench.mtf().geometric
    assert bench.mtf(geometric=True).geometric
    assert bench.polychromatic_mtf(geometric=True).geometric

    tools = DesignTools(OpticalModel(empty=True))
    tools.model.state = bench.state()
    assert tools.get_mtf()["geometric"] is False
    found = tools.get_mtf(geometric=True)
    assert found["geometric"] is True and found["notes"] == [mtf.GEOMETRIC_NOTE]
    assert tools.get_polychromatic_mtf(geometric=True)["geometric"] is True


def test_two_wavelengths_count_equally_and_land_where_they_land():
    """A paraxial lens has no colour, so two wavelengths give the one wavelength's MTF; the
    two are not told apart."""
    bench = defocused_lens(10.0, 1.0)
    single = bench.mtf(geometric=True)
    bench.set_field_wavelengths([500.0, WAVELENGTH_NM])
    colour = bench.polychromatic_mtf(geometric=True)
    assert colour.wavelengths_nm == [500.0, WAVELENGTH_NM]
    radius_mm = 0.05
    x = 2.0 * np.pi * radius_mm * colour.frequency[1:]
    limit = colour.limit_tangential[1:]
    assert colour.tangential[1:] == pytest.approx(np.abs(2.0 * j1(x) / x) * limit, abs=0.002)
    assert single.frequency[-1] == pytest.approx(colour.frequency[-1], rel=0.05)
