"""Tests of the Strehl ratio where the aberrations are too large to work it out (#551): reported
as about 0, with the bound and why, in the PSF's numbers and against field angle."""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import strehl_bound
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import psf_text, strehl_text
from raycrafter.core.wavefront import trace_wavefronts
from raycrafter.core.wavefront_results import PsfResult, compute_psf, compute_wavefront_vs_field
from raycrafter.core.zmx_import import load_zmx

DATA = Path(__file__).parents[1] / "data" / "zemax"


def oap() -> OpticalModel:
    """Thorlabs' MPD129-G01 off-axis parabola, from its own Zemax file."""
    model = OpticalModel(empty=True)
    model.state = load_zmx(DATA / "thorlabs_MPD129-G01.zmx", model.catalog).state
    return model


def at_angle(model: OpticalModel, angle_deg: float) -> OpticalModel:
    model.state.fields[0] = swung_to_angle(model.state, model.state.fields[0], angle_deg)
    return model


def test_the_oap_at_one_degree_has_a_strehl_ratio_of_about_0():
    """Zemax (evaluation, MPD129-G01 at 1 degree): RMS wavefront 16.1 waves, Strehl ratio 0.000.
    The rays cannot follow the wavefront for a PSF, but the Strehl ratio is known to be tiny."""
    model = at_angle(oap(), 1.0)
    result = compute_psf(model.state)
    assert result.unavailable_reason  # no picture
    assert result.rms_wavefront_waves == pytest.approx(16.1, rel=0.01)
    assert result.strehl == 0.0
    assert 0.0 < result.strehl_bound <= strehl_bound.ABOUT_ZERO
    assert result.notes == [strehl_bound.bound_note(np.array([result.strehl_bound]))]
    assert "Strehl ≈ 0 (< 0.01)" in psf_text(result)

    found = DesignTools(model).get_psf()
    assert found["strehl"] == 0.0 and 0.0 < found["strehl_bound"] <= 0.01


def test_against_field_angle_the_strehl_ratio_keeps_its_points():
    """The sweep of the same mirror to 1 degree: a Strehl ratio worked out up to 0.25 degrees,
    about 0 beyond, with a note; and a bound only where it is not worked out."""
    model = oap()
    result = compute_wavefront_vs_field(model.state, 1.0, 5)
    strehl, bound = result.strehl[0], result.strehl_bound[0]
    assert np.isfinite(strehl).all()
    assert strehl[0] == pytest.approx(1.0, abs=1e-3) and 0.0 < strehl[1] < 0.01
    assert np.isnan(bound[:2]).all()
    assert (strehl[2:] == 0.0).all() and (bound[2:] <= strehl_bound.ABOUT_ZERO).all()
    assert any(note.startswith("Strehl ratio ≈ 0 (below 0.01)") for note in result.notes)

    curves = DesignTools(model).get_wavefront_vs_field(1.0, 5)["curves"][0]
    assert curves["strehl"][-1] == 0.0 and curves["strehl_bound"][0] is None


def aberrated_waves():
    """Waves whose Strehl ratio can still be worked out, though small: coma (the off-axis
    parabola at 0.1 and 0.25 degrees), many waves of defocus, and spherical aberration."""
    for angle_deg in (0.1, 0.25):
        state = at_angle(oap(), angle_deg).state
        yield trace_wavefronts(state, [state.fields[0]], 129)[0]
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, front_z_mm=100.0)
    bench.set_field(0, diameter_mm=20.0)
    bench.set_image_z(201.0)
    state = bench.state()
    yield trace_wavefronts(state, [state.fields[0]], 129)[0]
    bench = Bench(empty=True)
    bench.add_lens("LA1050-A", front_z_mm=100.0)
    bench.flip_lens(0)  # flat side first: much spherical aberration
    bench.set_field(0, diameter_mm=20.0)
    bench.autofocus()
    state = bench.state()
    yield trace_wavefronts(state, [state.fields[0]], 129)[0]


@pytest.mark.parametrize("wave", list(aberrated_waves()))
def test_the_bound_is_above_the_strehl_ratio_where_both_can_be_worked_out(wave):
    assert wave.is_resolved
    strehl = wave.strehl()[0]
    assert strehl < 0.2
    assert strehl_bound.strehl_upper_bound(wave) > strehl


def test_a_perfect_image_has_a_bound_that_says_nothing():
    """All the light within an Airy radius: the estimate is 1 / 0.838, so the bound is 1."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, front_z_mm=100.0)
    bench.set_image_z(200.0)
    state = bench.state()
    (wave,) = trace_wavefronts(state, [state.fields[0]], 65)
    assert strehl_bound.strehl_upper_bound(wave) == strehl_bound.NOTHING_KNOWN
    assert strehl_bound.bound_text(1.0) == "-"


@pytest.mark.parametrize(
    "bound, text",
    [
        (0.004, "≈ 0 (< 0.01)"),
        (0.01, "≈ 0 (< 0.01)"),
        (0.023, "< 0.03"),
        (0.3, "< 0.3"),
        (math.nan, "-"),
    ],
)
def test_how_a_bound_reads(bound, text):
    assert strehl_bound.bound_text(bound) == text
    reported = strehl_bound.reported_strehl(bound)
    assert reported == 0.0 if bound <= strehl_bound.ABOUT_ZERO else math.isnan(reported)
    if not math.isnan(bound):
        assert strehl_text(reported, bound) == text


def test_a_strehl_ratio_worked_out_reads_as_before():
    assert strehl_text(0.91234) == "0.912"
    assert strehl_text(math.nan) == "-"


def fourier_strehl_and_bound(wave_waves, gradient, size: int = 256, padded: int = 2048):
    """The Strehl ratio of a pupil wave (in waves, over the unit disc) from the peak of a finely
    sampled Fourier transform, and the bound from its rays: each lands at minus the gradient of
    the wave, in units of lambda F / a (pupil radius a), where the Airy radius is 0.61."""
    centres = (np.arange(size) - (size - 1) / 2) / (size / 2)
    x, y = np.meshgrid(centres, centres)
    inside = x**2 + y**2 <= 1.0
    field = np.zeros((padded, padded), complex)
    field[:size, :size] = inside * np.exp(2j * np.pi * wave_waves(x, y))
    strehl = np.abs(np.fft.fft2(field)).max() ** 2 / inside.sum() ** 2
    slope_x, slope_y = gradient(x[inside], y[inside])
    rays = SimpleNamespace(
        ray_light=np.ones(slope_x.size),
        shown_airy_radius_mm=0.61,
        image_mm=np.column_stack([-slope_x, -slope_y]),
        tangent=None,  # a flat image
        chief_point_mm=(0.0, 0.0),
    )
    return strehl, strehl_bound.strehl_upper_bound(rays)


def test_the_bound_is_above_the_strehl_ratio_of_a_caustic():
    """Two of the module docstring's checks: a line focus (c x^2) and spherical aberration
    (c rho^4), both 4 waves RMS, whose Strehl ratios fall only slowly with the error (0.013 and
    0.010; Marechal would give 1e-275). The bound is above both, and not by too much."""
    line = 16.0  # RMS of c x^2 over the disc: c / 4
    strehl, bound = fourier_strehl_and_bound(
        lambda x, y: line * x**2, lambda x, y: (2.0 * line * x, 0.0 * y)
    )
    assert strehl == pytest.approx(0.0128, abs=5e-4)
    assert strehl < bound < 20.0 * strehl

    spherical = 4.0 / math.sqrt(1.0 / 5.0 - 1.0 / 9.0)  # RMS of rho^4: sqrt(1/5 - 1/9)
    strehl, bound = fourier_strehl_and_bound(
        lambda x, y: spherical * (x**2 + y**2) ** 2,
        lambda x, y: (4.0 * spherical * x * (x**2 + y**2), 4.0 * spherical * y * (x**2 + y**2)),
    )
    assert strehl == pytest.approx(0.0105, abs=5e-4)
    assert strehl < bound < 20.0 * strehl


def test_a_bound_that_says_nothing_is_not_given():
    """A bound of 1 (``NOTHING_KNOWN``) is no Strehl ratio at all: no note, and the PSF's text
    is as before #551, the reason alone."""
    assert strehl_bound.bound_note(np.array([strehl_bound.NOTHING_KNOWN, np.nan])) == ""
    assert not strehl_bound.is_known(strehl_bound.NOTHING_KNOWN)
    assert not strehl_bound.is_known(math.nan)
    result = PsfResult(
        field_index=0,
        wavelength_nm=587.6,
        unavailable_reason="No diffraction image: too aberrated",
        rms_wavefront_waves=3.0,
        strehl_bound=strehl_bound.NOTHING_KNOWN,
    )
    assert "Strehl" not in psf_text(result)
