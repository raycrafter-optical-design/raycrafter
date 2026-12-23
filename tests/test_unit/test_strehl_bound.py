"""Tests of the Strehl ratio where the aberrations are too large to work it out (#551): reported
as about 0, with the bound and why, in the PSF's numbers and against field angle."""

import math
from pathlib import Path

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import strehl_bound
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import psf_text, strehl_text
from raycrafter.core.wavefront import trace_wavefronts
from raycrafter.core.wavefront_results import compute_psf, compute_wavefront_vs_field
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
