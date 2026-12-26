"""The diffraction MTF far from focus, worked out frequency by frequency where the rays are too few
for the whole curve (``shifted_pupil``, #440): the curves as drawn, straight lines between their
points, against exact ones; and where the geometric MTF is still given."""

import tracemalloc
from dataclasses import replace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import mtf, mtf_pupil, shifted_pupil
from raycrafter.core.model import OpticalModel
from raycrafter.core.polychromatic import compute_polychromatic_mtf
from tests.test_unit.test_geometric_mtf import oap_at
from tests.test_unit.test_mtf import defocused_circular_pupil
from tests.test_unit.test_mtf_frequencies import (
    WAVELENGTH_NM,
    defocused_lens,
    usual_frequencies,
)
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


def overlap_mtf(
    frequency, axis, distance_mm, focus, point, mask, waves=None, half_widths_mm=(5.2, 5.2)
) -> np.ndarray:
    """The MTF of a lens (the stop) whose light, ``mask(x, y)`` of it, converges on ``focus``
    (x, y and the distance from the lens), seen on a plane ``distance_mm`` from the lens at
    ``point``: the pupil in the cosines of the lines from the lens to the point, known in closed
    form, laid over itself shifted (along y for ``axis`` 0, x for 1) and summed at the middles
    of 700 x 700 cells. No rays and nothing of RayCrafter's. ``waves(x, y)``: more path.
    ``half_widths_mm``: of the light on the lens, or a little more (a straight side must be the
    cells' own edge)."""
    wavelength_mm, cells = WAVELENGTH_NM * 1e-6, 700

    def pupil(cosine_l, cosine_m):
        along = np.sqrt(1.0 - cosine_l**2 - cosine_m**2)
        x = point[0] - distance_mm * cosine_l / along
        y = point[1] - distance_mm * cosine_m / along
        path = distance_mm / along - np.sqrt(
            (focus[0] - x) ** 2 + (focus[1] - y) ** 2 + focus[2] ** 2
        )
        more = 0.0 if waves is None else waves(x, y)
        return np.where(mask(x, y), 1.0 / along**2, 0.0), path / wavelength_mm + more

    half = np.array([each / np.hypot(each, distance_mm) for each in half_widths_mm])
    middle = [each / np.hypot(each, distance_mm) for each in point]
    sums = []
    for value in [0.0, *frequency]:
        shift = value * wavelength_mm * np.array([axis == 1, axis == 0])
        width = 2.0 * half - shift
        cosine_l, cosine_m = np.meshgrid(
            *(
                start + each * (np.arange(cells) + 0.5) / cells
                for start, each in zip(middle - half, width)
            )
        )
        here, phase_here = pupil(cosine_l, cosine_m)
        there, phase_there = pupil(cosine_l + shift[0], cosine_m + shift[1])
        overlap = here * there * np.exp(2j * np.pi * (phase_there - phase_here))
        sums.append(overlap.sum() * width.prod())
    return np.abs(sums[1:]) / np.abs(sums[0])


def waves_of(state) -> list:
    return mtf.trace_mtf_waves(state, [state.fields[0]])


def far(wave, step: float, obstructed: bool = False) -> shifted_pupil.FarFromFocus:
    """The wave's sums at any frequency, on a grid for the frequency ``step``."""
    surface = mtf_pupil.PupilSurface(wave, wave.chief_point_mm, obstructed, with_quadratic=True)
    return shifted_pupil.FarFromFocus(lambda finer: mtf_pupil.smooth_pupil(surface, step, finer))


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


@pytest.mark.parametrize("defocus_mm", [-20.0, 20.0])
@pytest.mark.parametrize("shape", ["ring", "rectangle", "cut", "coma", "finite object"])
def test_other_pupils_have_the_mtf_of_their_overlap(shape, defocus_mm):
    """Both sides of focus, tangential and sagittal, against ``overlap_mtf``."""
    bench = Bench(empty=True)
    angle_deg = 4.0 if shape in ("cut", "coma") else 0.0
    slope, waves = np.tan(np.radians(angle_deg)), None
    coma = {"w131_waves": 15.0} if shape == "coma" else {}
    bench.add_aberrated_lens(
        100.0,
        front_z_mm=300.0,
        diameter_mm=10.0,
        full_field_deg=4.0,
        wavelength_nm=WAVELENGTH_NM,
        **coma,
    )
    bench.set_stop(0)
    focus_mm = 100.0
    if shape == "finite object":
        focus_mm = 1.0 / (1.0 / 100.0 - 1.0 / 250.0)
        bench.set_finite_object(True)
        bench.set_source_z(50.0)
        bench.set_field(0, numerical_aperture=5.0 / np.hypot(5.0, 250.0))
        defocus_mm *= 1.5  # a slower beam
    else:
        bench.set_field(0, diameter_mm=10.0, angle_deg=angle_deg)
    bench.set_field(0, wavelength_nm=WAVELENGTH_NM)

    def mask(x, y):
        lit = x**2 + y**2 <= 25.0
        if shape == "ring":
            lit &= x**2 + y**2 >= 2.5**2
        elif shape == "rectangle":
            lit &= (np.abs(x) <= 4.0) & (np.abs(y) <= 1.5)
        elif shape == "cut":  # by a 6 mm hole 40 mm behind the lens, the light 4 degrees off axis
            lit &= (0.6 * x) ** 2 + (0.6 * y + 40.0 * slope) ** 2 <= 9.0
        return lit

    if shape == "ring":
        bench.insert_obstruction(290.0, shape="round", diameter_mm=5.0, vane_count=0)
    elif shape == "rectangle":
        bench.add_aperture(front_z_mm=299.0, width_mm=8.0, height_mm=3.0)
    elif shape == "cut":
        bench.add_aperture(front_z_mm=340.0, diameter_mm=6.0)
    elif shape == "coma":

        def waves(x, y):
            return -15.0 * (x**2 + y**2) * y / 125.0

    distance_mm = focus_mm + defocus_mm
    bench.set_image_z(300.0 + distance_mm)
    result = bench.mtf()
    assert not result.geometric and result.frequency.size == shifted_pupil.DRAWN_FREQUENCIES
    at = result.frequency[[40, 90, 170, 260, 400, 600, 790]]
    for axis, name in ((0, "tangential"), (1, "sagittal")):
        expected = overlap_mtf(
            at,
            axis,
            distance_mm,
            (0.0, focus_mm * slope, focus_mm),
            (0.0, distance_mm * slope),
            mask,
            waves,
            (4.0, 1.5) if shape == "rectangle" else (5.2, 5.2),
        )
        drawn = np.interp(at, result.frequency, getattr(result, name))
        assert drawn == pytest.approx(expected, abs=0.003)


def test_the_mtf_runs_on_where_the_method_changes():
    """A tenth of a millimetre further from focus the rays no longer resolve the wavefront: at the
    frequencies given, the MTF is the exact one on either side."""
    frequency = np.array([0.6, 1.2, 2.4, 3.5, 5.0])
    methods = []
    for defocus_mm in (8.2, 8.3):
        bench = defocused_lens(200.0 + defocus_mm)
        methods.append(waves_of(bench.state())[0].is_resolved)
        expected = overlap_mtf(
            frequency,
            0,
            100.0 + defocus_mm,
            (0.0, 0.0, 100.0),
            (0.0, 0.0),
            lambda x, y: x**2 + y**2 <= 25.0,
        )
        found = bench.mtf(frequencies=frequency)
        assert found.tangential == pytest.approx(expected, abs=0.001)
        assert found.sagittal == pytest.approx(expected, abs=0.001)
    assert methods == [True, False]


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
        bench = defocused_lens(200.3)
        if shape == "rectangle":
            bench.add_aperture(front_z_mm=90.0, width_mm=8.0, height_mm=3.0)
        state = bench.state()
    obstructed = shape == "vanes"
    waves = waves_of(state)
    usual = mtf.mtf_of_waves(waves, obstructed)
    assert not usual.geometric
    # Without the point at the corner of the rectangle's curve (``mtf_points``).
    frequency = usual_frequencies(usual)
    kept = np.isin(usual.frequency, frequency)
    ours = far(waves[0], frequency[1], obstructed)
    for axis, name in ((0, "tangential"), (1, "sagittal")):
        transfer, limit, resolved = ours.transfers(frequency, axis)
        assert resolved == frequency.size
        assert np.abs(transfer) == pytest.approx(getattr(usual, name)[kept], abs=1e-3)
        assert limit == pytest.approx(getattr(usual, f"limit_{name}")[kept], abs=1e-3)


# ------------------------------------------------------------------------- frequencies given


def test_given_frequencies_are_worked_out_each_and_take_the_same_path():
    bench = far_from_focus()
    default = bench.mtf()
    frequency = np.array([0.01, 0.7, 1.3, 2.9, default.frequency[-1]])
    given = bench.mtf(frequencies=frequency)
    assert not given.geometric
    assert given.tangential == pytest.approx(exact(frequency), abs=0.003)
    assert bench.mtf(frequencies=[1.3]).tangential[0] == pytest.approx(given.tangential[2])


def test_every_given_frequency_is_checked_also_before_one_past_the_cutoff():
    """60 waves of spherical aberration, resolved to a twelfth of the cutoff. No light is left past
    the cutoff, so nothing is unresolved there; those between were given as if they were."""
    bench = Bench(empty=True)
    bench.add_aberrated_lens(
        100.0, front_z_mm=100.0, diameter_mm=10.0, w040_waves=60.0, wavelength_nm=WAVELENGTH_NM
    )
    bench.set_field(0, diameter_mm=10.0, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(200.0)
    assert not bench.mtf().geometric
    cutoff = mtf._cutoff(waves_of(bench.state()))
    result = bench.mtf(frequencies=cutoff * np.array([0.01, 0.3, 0.5, 0.7, 1.2]))
    for name in ("tangential", "sagittal"):
        curve = getattr(result, name)
        assert np.isfinite(curve).tolist() == [True, False, False, False, True]
        assert curve[-1] == 0.0
    assert [note.split(" MTF ")[0] for note in result.notes] == ["Tangential", "Sagittal"]
    assert f"beyond {0.01 * cutoff:.3g} cycles/mm not shown" in result.notes[0]


def test_a_curve_unresolved_below_a_resolved_frequency_does_not_reach_it(monkeypatch):
    """Far shifted, little of the pupil is laid over itself, so the phase's steps may be small
    again: the frequencies below are looked at too."""
    found = far(waves_of(far_from_focus().state())[0], 1.0)
    monkeypatch.setattr(
        shifted_pupil._ShiftedPupil, "resolves", lambda _self, frequency: not 2.0 < frequency < 5.0
    )
    assert found.resolves_up_to(1.9, 0)
    assert not found.resolves_up_to(6.0, 0)


def test_agents_get_frequencies_as_low_as_they_ask_for():
    """Rounded to 0.01 cycles/mm, 0.004 was 0, and a steep curve's points were moved."""
    tools = DesignTools(OpticalModel(empty=True))
    tools.model.state = far_from_focus().state()
    found = tools.get_mtf(frequencies_cycles_per_mm=[0.004, 0.0161])
    assert found["frequency_cycles_per_mm"] == [0.004, 0.0161]
    assert not found["geometric"] and not found["notes"]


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
