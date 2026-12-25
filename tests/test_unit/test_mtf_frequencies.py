"""The MTF at frequencies the caller gives (``compute_mtf(frequencies=...)``, ``Bench.mtf``,
``get_mtf``): worked out at each, not read off the default curve; the default ones give the
default curves to the last bit."""

import dataclasses
import math

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import j1

from raycrafter import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import mtf
from raycrafter.core.model import OpticalModel
from tests.test_unit.test_cylinder_wavefront import (
    ZEMAX_PCX_TANGENTIAL,
    cylinder_pcx,
    pcx_on_its_line_focus,
)
from tests.test_unit.test_mtf import defocused_circular_pupil

WAVELENGTH_NM = 587.6
CURVES = ("tangential", "sagittal", "limit_tangential", "limit_sagittal")


def defocused_lens(image_z_mm: float, diameter_mm: float = 10.0) -> Bench:
    """A 10 mm beam on a perfect lens of 100 mm focal length (the stop) at z = 100 mm, the
    image plane at ``image_z_mm``, beyond the focus at 200 mm."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, front_z_mm=100.0)
    bench.set_field(0, diameter_mm=diameter_mm, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(image_z_mm)
    return bench


def assert_same(default: mtf.MtfResult, given: mtf.MtfResult) -> None:
    """Two results alike to the last bit, NaNs and notes included."""
    for key, value in dataclasses.asdict(default).items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(getattr(given, key), value, err_msg=key)
        else:
            assert getattr(given, key) == value, key


# ---------------------------------------------------------- the default frequencies, given


@pytest.mark.parametrize(
    "state",
    [
        defocused_lens(202.0).state(),
        cylinder_pcx(),  # on the reference sphere, the sagittal curve stopping short
        pcx_on_its_line_focus(48.3),  # the sagittal curve resolved at 0 alone
    ],
    ids=["defocused", "cylinder_pcx", "line_focus"],
)
def test_the_default_frequencies_given_give_the_default_curves_bit_for_bit(state):
    default = mtf.compute_mtf(state)
    assert default.frequency.size == mtf.MTF_FREQUENCIES
    assert_same(default, mtf.compute_mtf(state, frequencies=default.frequency))


def test_the_default_frequencies_of_a_geometric_mtf_give_its_curves():
    """The geometric transfer is the same sum at the same frequencies; the diffraction limit is
    worked out at each, where the default curves read it off their own grid of the limit."""
    bench = defocused_lens(202.0)
    default = bench.mtf(geometric=True)
    given = bench.mtf(geometric=True, frequencies=default.frequency)
    assert given.geometric and given.notes == default.notes
    for name in CURVES:
        assert getattr(given, name) == pytest.approx(getattr(default, name), abs=0.001)


# ------------------------------------------------------- between them: not interpolated


def test_the_diffraction_mtf_at_a_null_of_a_defocused_lens_is_hopkins():
    """4.2 waves of defocus (the image plane 2 mm beyond the focus; the defocus measured on the
    reference sphere, R = 102 mm, as in ``test_mtf``): at the first null of Hopkins' curve the
    MTF worked out there is within 0.002 of it, where the default curve read off at it is 0.06
    out, the null lying between its frequencies."""
    bench = defocused_lens(202.0)
    default = bench.mtf()
    cutoff = default.frequency[-1]
    defocus_waves = 0.5 * 25.0 * (1.0 / 100.0 - 1.0 / 102.0) / (WAVELENGTH_NM * 1e-6)

    fine = np.linspace(0.02 * cutoff, 0.5 * cutoff, 4001)
    hopkins = defocused_circular_pupil(fine, cutoff, defocus_waves)
    first_null = next(
        index
        for index in range(1, fine.size - 1)
        if hopkins[index] < min(hopkins[index - 1], hopkins[index + 1]) and hopkins[index] < 0.01
    )
    null = fine[first_null]
    expected = defocused_circular_pupil(np.array([null]), cutoff, defocus_waves)

    given = bench.mtf(frequencies=[null])
    assert given.frequency.tolist() == [null]
    for name in ("tangential", "sagittal"):
        assert getattr(given, name) == pytest.approx(expected, abs=0.002)
        interpolated = np.interp(null, default.frequency, getattr(default, name))
        assert abs(interpolated - expected[0]) > 0.03


def test_the_geometric_mtf_at_the_nulls_of_a_disc_is_zero():
    """The image plane 2 mm beyond the focus: a disc of radius 0.1 mm, whose transfer
    2 J1(x) / x (x = 2 pi a f) is 0 at the zeros of J1. Worked out there, the geometric MTF is
    within 0.001 of 0 (and of 2 J1(x) / x times the limit halfway between); the default curve
    read off at them is 0.003 out or more at the first four."""
    bench = defocused_lens(202.0)
    radius_mm = 0.1
    nulls = np.array([brentq(j1, start, start + 2.0) for start in (3.0, 6.5, 9.5, 13.0)]) / (
        2.0 * np.pi * radius_mm
    )
    default = bench.mtf(geometric=True)
    given = bench.mtf(geometric=True, frequencies=nulls)
    for name in ("tangential", "sagittal"):
        assert getattr(given, name) == pytest.approx(0.0, abs=0.001)
        interpolated = np.interp(nulls, default.frequency, getattr(default, name))
        assert np.all(interpolated > 0.0025)

    between = 0.5 * (nulls[:-1] + nulls[1:])
    given = bench.mtf(geometric=True, frequencies=between)
    x = 2.0 * np.pi * radius_mm * between
    expected = np.abs(2.0 * j1(x) / x) * given.limit_tangential
    assert given.tangential == pytest.approx(expected, abs=0.002)


def test_a_cylinders_tangential_mtf_at_zemaxs_frequencies():
    """``cylinder_pcx`` at the frequencies of Zemax's FFT MTF (as ``test_cylinder_wavefront``
    checks it on the default curve)."""
    frequencies = sorted(ZEMAX_PCX_TANGENTIAL)
    result = mtf.compute_mtf(cylinder_pcx(), frequencies=frequencies)
    expected = [ZEMAX_PCX_TANGENTIAL[frequency] for frequency in frequencies]
    assert result.tangential == pytest.approx(expected, abs=0.01)


# ------------------------------------------------------------------- the cutoff, checks


@pytest.mark.parametrize("geometric", [False, True])
def test_beyond_the_cutoff_the_mtf_is_zero(geometric):
    bench = defocused_lens(200.5)
    cutoff = bench.mtf().frequency[-1]
    result = bench.mtf(geometric=geometric, frequencies=[0.0, 1.01 * cutoff, 3.0 * cutoff])
    assert result.geometric == geometric
    for name in CURVES:
        assert getattr(result, name).tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-12)


@pytest.mark.parametrize(
    "frequencies",
    [[], [[1.0, 2.0]], [-1.0, 2.0], [1.0, math.nan], [2.0, 1.0], [1.0, 1.0]],
    ids=["empty", "nested", "negative", "nan", "decreasing", "repeated"],
)
def test_frequencies_that_are_not_increasing_are_refused(frequencies):
    with pytest.raises(ValueError, match="frequencies"):
        defocused_lens(202.0).mtf(frequencies=frequencies)


def test_agents_get_every_frequency_they_ask_for():
    bench = defocused_lens(202.0)
    tools = DesignTools(OpticalModel(empty=True))
    tools.model.state = bench.state()
    frequencies = list(np.linspace(0.0, 60.0, 40))

    found = tools.get_mtf(frequencies_cycles_per_mm=frequencies)

    expected = bench.mtf(frequencies=frequencies)
    assert len(found["frequency_cycles_per_mm"]) == 40
    assert found["tangential"] == pytest.approx(expected.tangential, abs=1e-5)
    assert len(tools.get_mtf()["frequency_cycles_per_mm"]) <= 25  # by default, thinned
