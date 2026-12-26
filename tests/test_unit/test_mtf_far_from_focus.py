"""The diffraction MTF far from focus, worked out frequency by frequency where the rays are too few
for the whole curve (``shifted_pupil``, #440): the curves as drawn, straight lines between their
points, against exact ones; and where the geometric MTF is still given."""

import tracemalloc
from dataclasses import replace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import mtf, shifted_pupil
from raycrafter.core.polychromatic import compute_polychromatic_mtf
from tests.test_unit.test_geometric_mtf import oap_at
from tests.test_unit.test_mtf import defocused_circular_pupil
from tests.test_unit.test_mtf_frequencies import WAVELENGTH_NM, defocused_lens
from tests.test_unit.test_vane_shares import telescope

CURVES = ("tangential", "sagittal", "limit_tangential", "limit_sagittal")
IMAGE_Z_MM = 220.0  # 20 mm beyond the focus of ``defocused_lens``


def far_from_focus() -> Bench:
    """A 10 mm beam 20 mm beyond the focus of a perfect f = 100 mm lens: 35 waves of defocus,
    more than a wave from ray to ray at the rim."""
    return defocused_lens(IMAGE_Z_MM)


def exact(frequency: np.ndarray) -> np.ndarray:
    """Hopkins' MTF of ``far_from_focus``, the pupil and the defocus as seen from the image plane
    (``test_mtf.test_far_from_focus_the_frequencies_follow_the_reference_sphere``)."""
    wavelength_mm, radius_mm = WAVELENGTH_NM * 1e-6, IMAGE_Z_MM - 100.0
    cutoff = 2.0 * 5.0 / (radius_mm * wavelength_mm)
    defocus_waves = 0.5 * 5.0**2 * (1.0 / 100.0 - 1.0 / radius_mm) / wavelength_mm
    return defocused_circular_pupil(frequency, cutoff, defocus_waves)


def waves_of(state) -> list:
    return mtf.trace_mtf_waves(state, [state.fields[0]])


def far(wave, step: float, obstructed: bool = False) -> shifted_pupil.FarFromFocus:
    """The wave's sums at any frequency, on a grid for the frequency ``step``."""
    surface = mtf._PupilSurface(wave, wave.chief_point_mm, obstructed, with_quadratic=True)
    return shifted_pupil.FarFromFocus(lambda finer: mtf._smooth_pupil(surface, step, finer))


# ---------------------------------------------------------------------- against exact curves


def test_the_drawn_curve_is_the_exact_one_nulls_included():
    result = far_from_focus().mtf()
    assert not result.geometric and not result.instead_of_diffraction and not result.notes
    # Between its points too: the curve has several nulls, some 0.5 cycles/mm apart.
    frequency = np.linspace(0.0, result.frequency[-1], 3001)
    expected = exact(frequency)
    assert np.sum(expected < 0.002) >= 3
    for name in ("tangential", "sagittal"):
        drawn = np.interp(frequency, result.frequency, getattr(result, name))
        assert np.max(np.abs(drawn - expected)) < 0.005


def test_an_off_axis_parabola_has_the_curve_of_four_times_the_rays(monkeypatch):
    """MPD129-G01 at 1 degree, 16 waves RMS of coma: against the ordinary whole-curve MTF, which
    513 rays across resolve, at that one's own frequencies."""
    state = oap_at(1.0)
    result = mtf.compute_mtf(state)
    assert not result.geometric
    monkeypatch.setattr(mtf, "MTF_PUPIL_SAMPLES", 513)
    (wave,) = waves_of(state)
    assert wave.is_resolved
    whole = mtf.mtf_of_waves([wave])
    shown = whole.frequency <= result.frequency[-1]
    assert shown.sum() >= 3
    given = mtf.compute_mtf(state, frequencies=whole.frequency[shown])
    for name in CURVES:
        expected = getattr(whole, name)[shown]
        assert getattr(given, name) == pytest.approx(expected, abs=0.003)


@pytest.mark.parametrize("shape", ["round", "rectangle", "vanes"])
def test_a_whole_number_of_samples_gives_the_usual_sums(shape):
    """Near focus, where both hold: at a shift of whole samples nothing is looked up between them,
    and the sums are ``mtf``'s own."""
    if shape == "vanes":
        state = telescope()
    else:
        bench = defocused_lens(200.5)
        if shape == "rectangle":
            bench.add_aperture(front_z_mm=90.0, width_mm=8.0, height_mm=3.0)
        state = bench.state()
    obstructed = shape == "vanes"
    waves = waves_of(state)
    usual = mtf.mtf_of_waves(waves, obstructed)
    assert not usual.geometric and usual.frequency.size == mtf.MTF_FREQUENCIES
    ours = far(waves[0], usual.frequency[1], obstructed)
    for axis, name in ((0, "tangential"), (1, "sagittal")):
        transfer, limit, resolved = ours.transfers(usual.frequency, axis)
        assert resolved == usual.frequency.size
        assert np.abs(transfer) == pytest.approx(getattr(usual, name), abs=1e-3)
        assert limit == pytest.approx(getattr(usual, f"limit_{name}"), abs=1e-3)


# ------------------------------------------------------------------------- frequencies given


def test_given_frequencies_are_worked_out_each_and_take_the_same_path():
    bench = far_from_focus()
    default = bench.mtf()
    frequency = np.array([0.01, 0.7, 1.3, 2.9, default.frequency[-1]])
    given = bench.mtf(frequencies=frequency)
    assert not given.geometric
    assert given.tangential == pytest.approx(exact(frequency), abs=0.003)
    assert bench.mtf(frequencies=[1.3]).tangential[0] == pytest.approx(given.tangential[2])
    # Past the cutoff no light is left.
    beyond = bench.mtf(frequencies=[1.3, 1e4])
    assert beyond.tangential[1] == 0.0 or np.isnan(beyond.tangential[1])


def test_a_low_frequency_takes_no_more_memory():
    bench = far_from_focus()
    tracemalloc.start()
    try:
        bench.mtf(frequencies=[0.001])
        peak_mb = tracemalloc.get_traced_memory()[1] / 1e6
    finally:
        tracemalloc.stop()
    assert peak_mb < 200.0


# ------------------------------------------------------------------------------ wavelengths


def test_two_wavelengths_landing_apart_add_as_complex_numbers():
    """Two equal patterns a distance d apart have |cos(pi f d)| times the contrast of one."""
    (wave,) = waves_of(far_from_focus().state())
    apart_mm = 0.2

    def moved(each):
        """The same light, its image ``apart_mm`` further along y."""
        return replace(each, phase_mm=each.summed_phase_mm - apart_mm * each.mtf_cosines[1])

    other = replace(moved(wave), edge=moved(wave.edge))
    frequency = np.linspace(0.0, 4.0, 41)
    both = mtf.mtf_of_waves([wave, other], frequencies=frequency)
    assert not both.geometric
    expected = exact(frequency) * np.abs(np.cos(np.pi * frequency * apart_mm))
    assert both.tangential == pytest.approx(expected, abs=0.005)
    assert both.sagittal == pytest.approx(exact(frequency), abs=0.005)


def test_the_colour_mtf_takes_it_too():
    bench = far_from_focus()
    bench.set_field_wavelengths([500.0, WAVELENGTH_NM])
    colour = compute_polychromatic_mtf(bench.state())
    assert not colour.geometric and colour.wavelengths_nm == [500.0, WAVELENGTH_NM]
    # So far from focus the MTF is set by where the rays land, alike at both wavelengths.
    single = far_from_focus().mtf()
    at = np.linspace(0.0, 4.0, 81)
    assert np.interp(at, colour.frequency, colour.tangential) == pytest.approx(
        np.interp(at, single.frequency, single.tangential), abs=0.01
    )


# ------------------------------------------------------------- where the geometric MTF stays


def test_curves_that_would_stop_before_the_geometric_ones_are_not_given(monkeypatch):
    """The user never sees less of a curve than the geometric MTF shows."""
    state = far_from_focus().state()
    monkeypatch.setattr(shifted_pupil, "LARGEST_PHASE_STEP_WAVES", 1e-4)
    result = mtf.compute_mtf(state)
    assert result.geometric and result.instead_of_diffraction
    assert result.notes[0].startswith("Too aberrated for a diffraction MTF")
    assert np.isfinite(result.tangential).all()
    geometric = mtf.compute_mtf(state, geometric=True)
    for name in CURVES:
        np.testing.assert_array_equal(getattr(result, name), getattr(geometric, name))


def test_rays_that_miss_the_reference_sphere_leave_the_geometric_mtf():
    """They have no phase on it."""
    (wave,) = waves_of(far_from_focus().state())
    assert not mtf.mtf_of_waves([wave]).geometric
    assert mtf.mtf_of_waves([replace(wave, misses_sphere=True)]).geometric


def test_too_few_rays_far_from_focus_say_so():
    """Three rays in a line fill no area."""
    (wave,) = waves_of(far_from_focus().state())
    line = np.flatnonzero(wave.row == wave.row.max() // 2)[::40]
    each_ray = {
        name: value[line]
        for name, value in vars(wave).items()
        if isinstance(value, np.ndarray) and value.shape[:1] == wave.row.shape
    }
    thin = replace(wave, edge=None, **each_ray)
    assert mtf.mtf_of_waves([thin]).unavailable_reason == "Too little light"


def test_where_the_usual_sum_holds_it_is_given_however_far_from_focus():
    """A slow beam far from focus, whose waves the rays do sample: the same 101 points as ever."""
    result = defocused_lens(207.0, 2.0).mtf()
    assert result.frequency.size == mtf.MTF_FREQUENCIES and not result.geometric


def test_the_spline_goes_through_a_null_that_a_line_would_cut_off():
    """OTF cos(f) of an image off to one side: |cos| has a cusp at pi / 2, between two points."""
    frequency = np.linspace(0.0, 3.0, 13)
    transfer = np.cos(frequency) * np.exp(5j * frequency)
    drawn = np.linspace(0.0, 3.5, 351)
    found = shifted_pupil.modulation_between(frequency, transfer, drawn)
    within = drawn <= 3.0
    assert found[within] == pytest.approx(np.abs(np.cos(drawn[within])), abs=0.001)
    assert np.isnan(found[~within]).all()
