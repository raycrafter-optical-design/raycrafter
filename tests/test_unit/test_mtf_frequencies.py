"""The MTF at frequencies the caller gives (``compute_mtf(frequencies=...)``, ``Bench.mtf``,
``get_mtf``): worked out at each, not read off the default curve; the default ones give the
default curves to the last bit."""

import dataclasses
import math
import tracemalloc

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import j1

from raycrafter import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import mtf, mtf_pupil
from raycrafter.core.model import OpticalModel
from tests.test_unit.test_cylinder_wavefront import (
    ZEMAX_PCX_TANGENTIAL,
    cylinder_pcx,
    pcx_on_its_line_focus,
)
from tests.test_unit.test_mtf import defocused_circular_pupil
from tests.test_unit.test_vane_shares import telescope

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


def usual_frequencies(result: mtf.MtfResult) -> np.ndarray:
    """The even frequencies of default curves, without those added between (``mtf_points``)."""
    return np.linspace(0.0, result.frequency[-1], mtf.MTF_FREQUENCIES)


def assert_same(default: mtf.MtfResult, given: mtf.MtfResult) -> None:
    """The default result at the frequencies of another, alike to the last bit, NaNs and notes
    included."""
    chosen = np.isin(default.frequency, given.frequency)
    for key, value in dataclasses.asdict(default).items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(getattr(given, key), value[chosen], err_msg=key)
        else:
            assert getattr(given, key) == value, key


# ---------------------------------------------------------- the default frequencies, given


@pytest.mark.parametrize(
    "state",
    [
        defocused_lens(200.5).state(),
        cylinder_pcx(),  # on the reference sphere, the sagittal curve stopping short
        pcx_on_its_line_focus(48.3),  # the sagittal curve resolved at 0 alone
    ],
    ids=["defocused", "cylinder_pcx", "line_focus"],
)
def test_the_default_frequencies_given_give_the_default_curves_bit_for_bit(state):
    default = mtf.compute_mtf(state)
    given = mtf.compute_mtf(state, frequencies=usual_frequencies(default))
    assert np.all(np.isin(given.frequency, default.frequency))
    assert_same(default, given)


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
    MTF worked out there is within 0.002 of it. The null lies between the 101 usual frequencies:
    a line between those is 0.06 out there, and the default curve has points at it."""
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
        curve = getattr(default, name)
        assert np.interp(null, default.frequency, curve) == pytest.approx(expected[0], abs=0.003)
        usual = usual_frequencies(default)
        line = np.interp(null, usual, curve[np.isin(default.frequency, usual)])
        assert abs(line - expected[0]) > 0.03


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


# ------------------------------------------------- far below the default step: the memory


def default_step(state) -> float:
    return float(usual_frequencies(mtf.compute_mtf(state))[1])


@pytest.mark.parametrize("geometric", [False, True])
def test_a_low_frequency_takes_no_more_memory_than_a_strip(geometric):
    """A grid for a tenth of the default step has 4 million samples, which took 1.7 GB at once,
    and one for a thousandth would have 4e10 (#440)."""
    bench = defocused_lens(202.0)
    step = default_step(bench.state())
    for part in (0.1, 0.001):
        tracemalloc.start()
        try:
            bench.mtf(geometric=geometric, frequencies=[part * step])
            peak_mb = tracemalloc.get_traced_memory()[1] / 1e6
        finally:
            tracemalloc.stop()
        assert peak_mb < 200.0


@pytest.mark.parametrize("make_state", [telescope, cylinder_pcx], ids=["vanes", "cylinder"])
def test_the_pupil_by_triangles_is_the_interpolators(make_state):
    """Each quantity, gone through triangle by triangle, is what the interpolator finds place by
    place; and the diffraction limit is the same with the pupil's phase and without."""
    state = make_state()
    waves = mtf.trace_mtf_waves(state, [state.fields[0]])
    surface = mtf_pupil.PupilSurface(waves[0], waves[0].chief_point_mm)
    step = 0.7 * default_step(state)
    grid = surface.grid(step)
    expected = surface.interpolate(*np.meshgrid(grid.along_l, grid.along_m))
    found = np.stack(grid._by_triangles(grid.along_m, [0, 1, 2, 3]), axis=-1)
    in_both = np.isfinite(found[..., 0]) & np.isfinite(expected[..., 0])
    # They may differ only on the outline itself, where ``rows`` asks the interpolator.
    assert np.count_nonzero(in_both) >= np.count_nonzero(np.isfinite(expected[..., 0])) - 1000
    np.testing.assert_allclose(found[in_both], expected[in_both], rtol=1e-9, atol=1e-11)
    whole = mtf._at_frequencies(waves, np.array([step]), False)
    limit = mtf._at_frequencies(waves, np.array([step]), False, limit_only=True)
    for axis in (0, 1):
        np.testing.assert_allclose(limit[axis].limit, whole[axis].limit, atol=1e-13)


@pytest.mark.parametrize("part", [0.23, 1.0, 2.6])
@pytest.mark.parametrize("make_state", [telescope, cylinder_pcx], ids=["vanes", "cylinder"])
def test_the_strips_give_the_whole_grids_values(monkeypatch, make_state, part):
    """The same sums, added up in another order: alike to rounding, in strips of a few rows,
    fewer than the pupil is shifted by, as in one piece."""
    state = make_state()
    frequencies = [part * default_step(state)]
    whole = mtf.compute_mtf(state, frequencies=frequencies)
    monkeypatch.setattr(mtf, "STRIP_SAMPLES", 3000)
    strips = mtf.compute_mtf(state, frequencies=frequencies)
    assert strips.notes == whole.notes
    for name in CURVES:
        np.testing.assert_allclose(getattr(strips, name), getattr(whole, name), atol=1e-13)


@pytest.mark.parametrize("make_state", [telescope, cylinder_pcx], ids=["vanes", "cylinder"])
def test_a_shift_by_part_of_a_step_gives_the_finer_grids_values(monkeypatch, make_state):
    """Below 1 / FINEST_GRID of the default step the pupil is shifted by part of a step: moved up
    to an eighth of a step here, it is within 1e-4 of the grid the frequency is a whole step of."""
    state = make_state()
    frequencies = [0.12 * default_step(state)]
    finer_grid = mtf.compute_mtf(state, frequencies=frequencies)
    monkeypatch.setattr(mtf, "FINEST_GRID", 8)
    part_step = mtf.compute_mtf(state, frequencies=frequencies)
    assert part_step.notes == finer_grid.notes
    for name in CURVES:
        given, expected = getattr(part_step, name), getattr(finer_grid, name)
        assert not np.array_equal(given, expected)  # another grid
        np.testing.assert_allclose(given, expected, atol=1e-4)
