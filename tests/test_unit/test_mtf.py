"""Tests of the MTF tab, ``compute_mtf``: RayCrafter's own rays (#174), and where there is no MTF."""

import math

import numpy as np
import pytest
from optiland.mtf import FFTMTF

from raycrafter import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import examples, mtf_pupil
from raycrafter.core import mtf as mtf_module
from raycrafter.core.apertures import make_aperture
from raycrafter.core.beam_profile import gaussian_diffraction_limit
from raycrafter.core.optic_builder import build_optic_for_beam
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.polychromatic import compute_polychromatic_mtf
from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.state import BeamField, OpticalState
from raycrafter.core.windows import make_window
from raycrafter.report import build_report_html, figures
from tests.act508 import act508_bench, act508_model

WAVELENGTH_NM = 587.6


def ideal_curve(frequency: np.ndarray, cutoff: float) -> np.ndarray:
    """The MTF of an aberration-free circular pupil."""
    ratio = np.clip(frequency / cutoff, 0.0, 1.0)
    return (2 / np.pi) * (np.arccos(ratio) - ratio * np.sqrt(1 - ratio**2))


def test_a_uniform_circular_pupil_keeps_its_curve_on_a_coarse_grid(monkeypatch):
    """The cells the pupil's edge cuts count for the share of them inside. A quarter as many
    frequencies make the resampled grid's cells four times as wide (50 across the pupil), so the
    edge's cells matter more: a perfect lens's MTF is then 0.0017 from the circle's exact one,
    and was 0.0041 with each cell counted whole or not at all."""
    monkeypatch.setattr(mtf_module, "MTF_FREQUENCIES", 26)
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 20.0, diameter_mm=25.4)
    bench.set_field(0, diameter_mm=10.0)
    bench.set_image_z(120.0)
    state = bench.state()

    result = mtf_module.compute_mtf(state)

    cutoff = 2.0 * math.sin(math.atan(5.0 / 100.0)) / (state.fields[0].wavelength_nm * 1e-6)
    for curve in (result.tangential, result.sagittal):
        assert curve == pytest.approx(ideal_curve(result.frequency, cutoff), abs=0.0025)


def test_each_cell_of_the_grid_has_the_share_of_it_inside_the_outline():
    """A six-sided outline with two sides along m and two along l: cells wholly inside have 1,
    those outside 0, and the shares add up to its area."""
    outline = np.array([[0.0, 0.0], [0.7, 0.0], [1.0, 0.3], [1.0, 0.8], [0.3, 0.8], [0.0, 0.5]])
    area = 0.8 - 2 * 0.5 * 0.3 * 0.3
    spacing = 0.0137
    along_l, along_m = (np.arange(0.0, top + 0.5 * spacing, spacing) for top in (1.0, 0.8))

    share = mtf_pupil._share_inside(outline, along_l, along_m, spacing, spacing)

    assert np.sum(share) * spacing**2 == pytest.approx(area, rel=1e-4)
    assert share.max() == 1.0 and share.min() == 0.0
    assert share[20, 30] == 1.0  # well inside
    assert share[0, 0] == pytest.approx(0.25, abs=0.02)  # a corner: a quarter of its cell


@pytest.mark.parametrize("turn_deg", [0.0, 10.0, 45.0])
def test_a_narrow_pupil_turned_to_the_shift_counts_only_the_light_in_both(turn_deg):
    """A rectangle 1 by 0.06, 11 cells across its narrow side, laid over itself. Where opposite
    sides cut the two cells of a product, less light is in both than the smaller of the two
    shares: counted by that share, the curve lay up to 0.013 (10 deg) and 0.010 (45 deg) too
    high."""
    long_side, short_side, wavelength_nm = 1.0, 0.06, 500.0
    sine, cosine = math.sin(math.radians(turn_deg)), math.cos(math.radians(turn_deg))
    v, u = np.meshgrid(
        np.linspace(-0.5, 0.5, 41) * short_side, np.linspace(-0.5, 0.5, 201) * long_side
    )
    row, column = (index.ravel() for index in np.indices(u.shape))
    pupil_x, pupil_y = (u * cosine - v * sine).ravel(), (u * sine + v * cosine).ravel()
    wave = PupilWave(
        wavelength_nm,
        chief_point_mm=(0.0, 0.0),
        phase_mm=np.zeros(u.size),
        cosine_l=0.05 * pupil_x,
        cosine_m=0.05 * pupil_y,
        row=row,
        column=column,
        pupil_x=pupil_x,
        pupil_y=pupil_y,
        image_mm=np.zeros((u.size, 2)),
        amplitude=np.ones(u.size),
        focus_ratio=0.0,
    )

    result = mtf_module.mtf_of_waves([wave])

    shift = result.frequency * wavelength_nm * 1e-6 / 0.05  # in the rectangle's units
    for curve, along_long, along_short in (
        (result.sagittal, cosine, sine),
        (result.tangential, sine, cosine),
    ):
        overlap = np.clip(1.0 - shift * along_long / long_side, 0.0, None) * np.clip(
            1.0 - shift * along_short / short_side, 0.0, None
        )
        assert curve == pytest.approx(overlap, abs=0.002)


def at_quarter_cutoff(result: mtf_module.MtfResult, name: str) -> float:
    """One of the result's curves a quarter of the way to its cutoff."""
    return float(np.interp(0.25 * result.frequency[-1], result.frequency, getattr(result, name)))


def assert_is_the_colour_mtf_of_one_wavelength(bench: Bench) -> mtf_module.MtfResult:
    """The MTF is non-empty and is that of ``compute_polychromatic_mtf`` (one wavelength)."""
    state = bench.state()
    result, colour = mtf_module.compute_mtf(state), compute_polychromatic_mtf(state)
    assert result.frequency.size and not result.unavailable_reason
    assert result.frequency == pytest.approx(colour.frequency)
    for name in ("tangential", "sagittal", "limit_tangential", "limit_sagittal"):
        assert getattr(result, name) == pytest.approx(getattr(colour, name), abs=1e-9)
    return result


# ------------------------------------------------------------------ against theory


@pytest.mark.parametrize("angle_deg", [0.0, 2.0])
def test_on_axis_it_agrees_with_optilands_fft_mtf(angle_deg):
    """An independent check: Optiland's own method, called here, where its pupil model is
    right (a beam centred on the first lens)."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", front_z_mm=100.0)
    bench.set_field(0, diameter_mm=10.0, angle_deg=angle_deg, wavelength_nm=WAVELENGTH_NM)
    bench.autofocus()
    state = bench.state()

    ours = mtf_module.compute_mtf(state)
    theirs = FFTMTF(build_optic_for_beam(state, state.selected_field), num_rays=128)

    frequency = np.linspace(0.0, 0.8 * ours.frequency[-1], 20)
    for index, name in enumerate(("tangential", "sagittal")):
        assert np.interp(frequency, ours.frequency, getattr(ours, name)) == pytest.approx(
            np.interp(frequency, theirs.freq_tang[0], theirs.mtf[0][index]), abs=0.01
        )


def test_an_aberration_free_lens_has_the_mtf_of_a_circular_pupil():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, front_z_mm=100.0)
    bench.set_field(0, diameter_mm=10.0, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(200.0)

    result = bench.mtf()

    # The cutoff is 2 NA / wavelength, with NA = half the beam over the focal length.
    cutoff = 2.0 * math.sin(math.atan(5.0 / 100.0)) / (WAVELENGTH_NM * 1e-6)
    assert result.frequency[-1] == pytest.approx(cutoff, rel=0.005)
    expected = ideal_curve(result.frequency, result.frequency[-1])
    for name in ("tangential", "sagittal", "limit_tangential", "limit_sagittal"):
        assert getattr(result, name) == pytest.approx(expected, abs=0.005)


def defocused_circular_pupil(
    frequency: np.ndarray, cutoff: float, defocus_waves: float, signed: bool = False
) -> np.ndarray:
    """Hopkins' MTF of a circular pupil with ``defocus_waves`` of defocus (W020) at its rim:
    the overlap of the pupil (radius 1) with itself shifted by d = 2 frequency / cutoff, in which
    the defocus phases leave 2 pi W020 x 2 d x; summed along y, analytically. ``signed``: the OTF,
    which is real here."""
    values = []
    for shift in 2.0 * np.clip(frequency / cutoff, 0.0, 1.0):
        x = np.linspace(-(1.0 - shift / 2.0), 1.0 - shift / 2.0, 20001)
        chord = np.sqrt(np.clip(1.0 - (np.abs(x) + shift / 2.0) ** 2, 0.0, None))
        values.append(
            (2.0 / np.pi) * np.trapezoid(chord * np.cos(4.0 * np.pi * defocus_waves * shift * x), x)
        )
    return np.array(values) if signed else np.abs(np.array(values))


def test_far_from_focus_the_frequencies_follow_the_reference_sphere():
    """#558: a 2 mm beam on an ideal f = 100 mm lens (the stop), the image plane 7 mm beyond the
    focus. The pupil seen from the image is h / R across (R = 107 mm, the lens to the plane),
    not h / f as the rays' angles are: the cutoff is 2 h / (lambda R), 31.8 cycles/mm (34.0 on
    the rays' angles, as before), and the curve is Hopkins' defocused pupil with the defocus
    measured on that sphere, h^2 (1 / f - 1 / R) / 2 = 0.557 waves. Zemax's Huygens MTF
    agrees with it to 0.01 (the evaluation's ``mtf_far_from_focus_f50``)."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, front_z_mm=100.0)
    bench.set_field(0, diameter_mm=2.0, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(207.0)

    result = bench.mtf()

    wavelength_mm = WAVELENGTH_NM * 1e-6
    cutoff = 2.0 * 1.0 / (107.0 * wavelength_mm)
    assert result.frequency[-1] == pytest.approx(cutoff, rel=0.002)
    defocus_waves = 0.5 * (1.0 / 100.0 - 1.0 / 107.0) / wavelength_mm
    frequency = np.array([2.0, 4.0, 6.0, 10.0, 16.0, 24.0])
    expected = defocused_circular_pupil(frequency, cutoff, defocus_waves)
    for name in ("tangential", "sagittal"):
        assert np.interp(frequency, result.frequency, getattr(result, name)) == pytest.approx(
            expected, abs=0.005
        )


def object_under_coverslip() -> Bench:
    """The evaluation's ``immersion_object_under_coverslip``: an object point in water under a
    coverslip, NA 0.03, through an AC254-050-A, in focus. Its exit pupil is 1.4 mm beyond the
    focus, the light on the reference sphere about 2.3 Fresnel zones across seen from there."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-050-A", front_z_mm=146.17)
    bench.set_finite_object()
    bench.set_source_z(50.0)
    bench.add_window(front_z_mm=51.0, diameter_mm=22.0, thickness_mm=0.17, material="N-BK7")
    bench.set_source_medium("WATER")
    bench.set_field(0, height_y_mm=0.0, numerical_aperture=0.03, wavelength_nm=550.0)
    bench.autofocus()
    return bench


def test_an_exit_pupil_close_to_the_focus_keeps_the_rays_own_cutoff():
    """#558: the rays do not give the light on a sphere so near the focus: laid out on it, the
    cutoff was 119 cycles/mm, beyond 2 NA / lambda (101, Zemax's FFT MTF). It is laid out on
    the sphere through the lens (``summed_sphere.summed_radius_mm``)."""
    result = object_under_coverslip().mtf()

    # The light leaves the lens at NA 0.0277 (the rays' own), whatever the sphere.
    assert result.frequency[-1] == pytest.approx(100.7, rel=0.005)


def test_moving_the_image_plane_towards_a_near_exit_pupil_keeps_the_rays_own_cutoff():
    """#558: the sphere's Fresnel number was first measured from the image plane, theta^2 R /
    lambda, which grows as the plane nears the exit pupil: 0.75 to 2 mm beyond focus the pupil
    went on the sphere, with cutoffs of 250 to 520 cycles/mm, and the MTF at 10 cycles/mm rose
    0.75 mm beyond focus above its value at focus. The sphere is the one through the lens,
    97.7 mm from the focus, wherever the plane is: the cutoff goes as 1 over its radius."""
    bench = object_under_coverslip()
    focus_z = bench.image_z_mm
    at_10 = {}
    for defocus_mm in np.arange(-2.0, 2.01, 0.25):
        bench.set_image_z(focus_z + defocus_mm)
        result = bench.mtf()
        expected = 100.7 * 97.7 / (97.7 + defocus_mm)
        assert result.frequency[-1] == pytest.approx(expected, rel=0.005)
        at_10[round(float(defocus_mm), 2)] = float(
            np.interp(10.0, result.frequency, result.tangential)
        )

    # Within a millimetre either side it falls away from the focus, step by step.
    behind = [at_10[round(-step * 0.25, 2)] for step in range(5)]
    beyond = [at_10[round(step * 0.25, 2)] for step in range(5)]
    assert behind == sorted(behind, reverse=True)
    assert beyond == sorted(beyond, reverse=True)


def test_all_the_wavelengths_of_a_field_lay_their_pupils_out_alike():
    """#558: a beam's pupils are laid out on the exit pupil's sphere at every wavelength, though
    the light there is few Fresnel zones across (6.7 at 450 nm, 3.8 at 800 nm): where that was
    under 5 the MTF took the rays' own cosines, 7 % off here."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, front_z_mm=100.0)
    bench.set_field(0, diameter_mm=1.1, wavelength_nm=587.6)
    bench.set_image_z(207.0)
    bench.set_field_wavelengths([450.0, 800.0])
    state = bench.state()

    waves = mtf_module.trace_mtf_waves(state, state.fields)

    assert [wave.chief.summed_radius_mm for wave in waves] == pytest.approx([107.0, 107.0])
    assert all(wave.edge is not None and not wave.edge.misses_sphere for wave in waves)
    # The cutoff at 450 nm: the beam over the pupil's distance, over the wavelength.
    assert compute_polychromatic_mtf(state).frequency[-1] == pytest.approx(
        1.1 / 107.0 / 450e-6, rel=0.002
    )


def test_a_gaussian_beam_has_the_limit_of_a_gaussian_pupil_and_the_wider_beam_is_not_cut():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, front_z_mm=100.0)
    bench.set_field(0, diameter_mm=10.0, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(200.0)
    uniform = bench.mtf()
    model = act508_model()
    model.state = bench.state()
    model.set_beam_profile("gaussian")

    result = mtf_module.compute_mtf(model.state)

    # The beam's edge is the rim of the pupil, so the pupil is the unit one (see
    # ``gaussian_diffraction_limit``).
    expected = gaussian_diffraction_limit(result.frequency / result.frequency[-1], 1.0)
    assert result.limit_tangential == pytest.approx(expected, abs=0.01)
    assert result.tangential == pytest.approx(expected, abs=0.01)
    assert result.frequency[-1] == pytest.approx(uniform.frequency[-1], rel=1e-6)
    assert not np.allclose(result.limit_tangential, uniform.limit_tangential, atol=0.02)


def test_a_clipped_beam_has_the_cutoff_of_the_light_that_gets_through():
    bench = Bench(empty=True)
    bench.add_lens("AC254-200-A", front_z_mm=100.0)
    bench.add_aperture(60.0, 8.0)
    bench.set_field(0, diameter_mm=20.0, wavelength_nm=WAVELENGTH_NM)
    bench.autofocus()

    result = mtf_module.compute_mtf(bench.state())

    # 2 NA / wavelength, with NA the sine of the marginal ray's angle (the 8 mm aperture's edge
    # is 4 mm from the axis, and the lens's spherical aberration shortens its focus a little):
    # 68.07 cycles/mm. The wavefront's rays are laid over the light that gets through, so its
    # edge is found to within about 0.5%, not to a step of the grid over the whole beam (#174;
    # it was 66.4).
    assert result.frequency[-1] == pytest.approx(68.07, rel=0.006)


CUT_CONE_IMAGE_Z_MM = 536.2874251401599


def cut_cone(numerical_aperture: float, height_y_mm: float) -> Bench:
    """The evaluation design ``cut_cone_object_point``: an AC254-100-A doublet 400 mm from the
    object point, whose rim passes only NA 0.0317 of any cone."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", front_z_mm=400.0)
    bench.set_finite_object()
    bench.set_source_z(0.0)
    bench.set_field(0, height_y_mm=height_y_mm, numerical_aperture=numerical_aperture)
    bench.set_image_z(CUT_CONE_IMAGE_Z_MM)
    return bench


@pytest.mark.parametrize("height_y_mm", [0.0, 1.0])
def test_the_cutoff_does_not_depend_on_how_much_of_the_cone_the_rim_discards(height_y_mm):
    """#174: with the cone at NA 0.3, 145 of 12853 rays got through and the cutoff fell from
    343 to 309 cycles/mm, because the edge of the light was found only to a step of the grid
    over the whole cone."""
    cutoffs = [
        mtf_module.compute_mtf(cut_cone(numerical_aperture, height_y_mm).state()).frequency[-1]
        for numerical_aperture in (0.04, 0.3)
    ]

    assert cutoffs[1] == pytest.approx(cutoffs[0], rel=0.005)
    # Zemax's FFT MTF of this design (evaluation PR #56): 347.8 on axis, 346.2 at 1 mm.
    assert cutoffs[0] == pytest.approx(347.0, rel=0.01)


@pytest.mark.parametrize("height_y_mm", [0.0, 1.0])
def test_a_cut_pupils_mtf_does_not_depend_on_the_grid(height_y_mm, monkeypatch):
    """#579: where the lens's rim cuts the cone, rays traced on the rim take the interpolated
    pupil out to it. Without them it ended at the grid's outer rays, up to a cell inside: 129
    and 257 rays across differed by 0.0041 (0 mm) and 0.0034 (1 mm), and the curve lay 0.006
    from Zemax's Huygens MTF (evaluation #263); with them, by 0.0002."""
    state = cut_cone(0.04, height_y_mm).state()
    results = []
    for samples in (129, 257):
        monkeypatch.setattr(mtf_module, "MTF_PUPIL_SAMPLES", samples)
        results.append(mtf_module.compute_mtf(state))
    coarse, fine = results
    for name in ("tangential", "sagittal"):
        on_fine = np.interp(coarse.frequency, fine.frequency, getattr(fine, name))
        assert np.max(np.abs(getattr(coarse, name) - on_fine)) <= 4e-4


def test_a_rectangular_opening_has_the_mtf_of_a_rectangle():
    """The evaluation design rectangular_aperture_and_block on axis: a 30 mm beam through a
    20 x 12 mm aperture and a 14 x 25 mm glass block (a plane plate in collimated light: no
    aberration), focused by an ideal lens. The light is a 14 x 12 mm rectangle, whose MTF along
    each axis is 1 - f / f_c. With rays on the edge of the light (#579) 0.0048 / 0.0029 off
    (tangential / sagittal), where it was 0.0059 / 0.0078 ending at the grid's outer rays; most
    of the rest is the resampled pupil's cells counted whole."""
    state = OpticalState(elements=[], fields=[BeamField(diameter_mm=30.0, wavelength_nm=587.6)])
    state.source_gap_locked = False
    state.elements.append(make_aperture(20.0, rectangle_mm=(20.0, 12.0)))
    state.elements.append(
        make_window(thickness_mm=25.0, material="N-BK7", z=60.0, width_mm=14.0, height_mm=25.0)
    )
    state.elements.append(make_paraxial_lens(100.0, 100.0, 50.0))
    state.image_z = 200.0

    result = mtf_module.compute_mtf(state)

    for name, half_mm, worst in (("tangential", 6.0, 0.0053), ("sagittal", 7.0, 0.0035)):
        cutoff = 2.0 * half_mm / math.hypot(half_mm, 100.0) / (587.6e-6)  # 2 sin / wavelength
        expected = np.clip(1.0 - result.frequency / cutoff, 0.0, 1.0)
        assert np.max(np.abs(getattr(result, name) - expected)) < worst


def test_a_mirror_that_clips_one_way_swaps_tangential_and_sagittal_with_its_turn():
    curves = {}
    for turn_deg in (0.0, 90.0):
        bench = Bench(empty=True)
        bench.add_lens("ACT508-200-A", front_z_mm=100.0)
        bench.add_mirror(z_mm=50.0, shape="round", diameter_mm=14.0, turn_deg=turn_deg)
        bench.set_field(0, diameter_mm=24.0)
        bench.set_image_z(307.2)
        curves[turn_deg] = bench.mtf()
    first, second = curves[0.0], curves[90.0]
    np.testing.assert_allclose(first.tangential, second.sagittal, atol=0.01)
    np.testing.assert_allclose(first.sagittal, second.tangential, atol=0.01)
    np.testing.assert_allclose(first.limit_tangential, second.limit_sagittal, atol=0.01)
    assert not np.allclose(first.tangential, first.sagittal, atol=0.05)  # the pupil is uneven
    # The limits are of the pupil that gets through, so a narrower axis lies below the other.
    assert not np.allclose(first.limit_tangential, first.limit_sagittal, atol=0.05)
    assert not first.limits_agree


# ------------------------------------------------------------- what the old pupil got wrong


def test_a_beams_offset_changes_the_mtf_of_a_lens_with_aberration_but_not_an_ideal_one():
    """#10: Optiland's pupil was centred on the first lens whatever the offset."""
    real = Bench(empty=True)
    real.add_lens("AC254-100-A", front_z_mm=150.0)
    real.set_field(0, diameter_mm=10.0, wavelength_nm=WAVELENGTH_NM)
    real.autofocus()
    centred = real.mtf()
    real.set_field(0, offset_mm=8.0)
    offset = real.mtf()
    assert at_quarter_cutoff(offset, "tangential") < at_quarter_cutoff(centred, "tangential") - 0.1

    ideal = Bench(empty=True)
    ideal.add_paraxial_lens(100.0, front_z_mm=100.0)
    ideal.set_field(0, diameter_mm=10.0, wavelength_nm=WAVELENGTH_NM)
    ideal.set_image_z(200.0)
    centred = ideal.mtf()
    ideal.set_field(0, offset_mm=8.0)
    offset = ideal.mtf()
    np.testing.assert_allclose(offset.tangential, centred.tangential, atol=0.01)
    np.testing.assert_allclose(offset.sagittal, centred.sagittal, atol=0.01)


@pytest.mark.parametrize(
    ("numerical_aperture", "cut_by_the_rim"), [(0.1, False), (0.2, True), (0.4, True)]
)
def test_the_cutoff_of_an_object_points_cone_is_that_of_the_light_that_gets_through(
    numerical_aperture, cut_by_the_rim
):
    """#142: the script of the issue. The lens is 50.8 mm across, 200 mm from the object, so
    its rim cuts any cone of more than NA 0.126: Optiland gave 709 and 1419 cycles/mm."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, front_z_mm=200.0)
    bench.set_finite_object()
    bench.set_source_z(0.0)
    bench.set_field(0, height_y_mm=0.0, numerical_aperture=numerical_aperture)
    bench.set_image_z(400.0)

    result = bench.mtf()

    wavelength_mm = bench.state().selected_field.wavelength_nm * 1e-6
    rim_sine = math.sin(math.atan(25.4 / 200.0))
    sine = rim_sine if cut_by_the_rim else numerical_aperture
    assert result.frequency[-1] == pytest.approx(2.0 * sine / wavelength_mm, rel=0.02)
    assert result.frequency[-1] < 460.0
    assert result.tangential == pytest.approx(result.limit_tangential, abs=0.02)


def test_a_beam_pivoting_in_front_of_the_first_lens_has_the_mtf_of_its_own_rays():
    """#169: the beam pivots 150 mm before the lens, so it crosses the lens off its centre and
    the rim cuts some of it. The result is the colour MTF's at that one wavelength."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", front_z_mm=150.0)
    bench.set_field(0, diameter_mm=10.0, angle_deg=6.0)
    bench.autofocus()

    result = assert_is_the_colour_mtf_of_one_wavelength(bench)

    assert result.tangential[0] == pytest.approx(1.0)
    assert np.all(result.tangential <= result.limit_tangential + 0.01)
    assert np.all(result.sagittal <= result.limit_sagittal + 0.01)


def test_a_beam_pivoting_at_a_fold_mirror_has_an_mtf():
    """#169: the moved beam used to miss the mirror, and the result was clipped or empty."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-200-A", front_z_mm=150.0)
    bench.add_mirror(z_mm=60.0, diameter_mm=14.0)
    bench.set_field(0, diameter_mm=8.0, angle_deg=5.0)
    bench.autofocus()

    result = assert_is_the_colour_mtf_of_one_wavelength(bench)

    assert np.all(result.tangential <= result.limit_tangential + 0.01)


def test_a_scanner_changes_the_mtf_at_each_scan_angle():
    """#134: with a scanner, the beam is the laser the mirror sends, not a round beam."""

    def scan_bench(mirror: bool) -> Bench:
        bench = Bench(empty=True)
        bench.add_paraxial_lens(100.0, front_z_mm=150.0)
        bench.lock_source_gap(False)
        bench.set_source_z(0.0)
        bench.set_image_z(250.0)
        bench.set_field(0, diameter_mm=8.0, wavelength_nm=WAVELENGTH_NM)
        if mirror:
            scanner = bench.add_mirror(z_mm=50.0, diameter_mm=8.0, turn_deg=90.0)
            bench.set_mirror_scan(scanner.index, max_angle_deg=10.0, angle_count=3)
        return bench

    without, scanned = scan_bench(False), scan_bench(True)
    assert len(scanned.state().fields) == 3
    scanned.select_field(2)  # the largest angle
    without.set_field(0, angle_deg=scanned.state().selected_field.angle_deg)

    on = assert_is_the_colour_mtf_of_one_wavelength(scanned)
    off = without.mtf()

    assert at_quarter_cutoff(on, "tangential") != pytest.approx(
        at_quarter_cutoff(off, "tangential"), abs=0.02
    )


def test_a_field_can_be_asked_for_by_number():
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", front_z_mm=100.0)
    bench.set_field(0, diameter_mm=10.0)
    bench.add_field(diameter_mm=10.0, angle_deg=3.0)
    bench.select_field(0)
    bench.autofocus()

    other = bench.mtf(1)

    assert other.tangential == pytest.approx(compute_polychromatic_mtf(bench.state(), 1).tangential)
    assert not np.allclose(other.tangential, bench.mtf(0).tangential, atol=0.01)
    with pytest.raises(ValueError, match="no field 5"):
        bench.mtf(5)
    with pytest.raises(IndexError):
        mtf_module.compute_mtf(bench.state(), 5)


# ------------------------------------------------------------------ where there is no MTF


@pytest.mark.parametrize(
    ("part_number", "diameter_mm"),
    [
        ("AC254-100-A", 20.0),
        ("LC1715", 5.0),
    ],
)
def test_rays_that_cannot_be_traced_give_an_empty_result_with_a_reason(part_number, diameter_mm):
    bench = Bench(empty=True)
    bench.add_lens(part_number)
    bench.set_field(0, diameter_mm=diameter_mm, angle_deg=80.0)

    result = mtf_module.compute_mtf(bench.state())

    assert not result.frequency.size and result.unavailable_reason


def test_with_no_light_through_it_says_so():
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", front_z_mm=100.0)
    bench.add_aperture(60.0, 0.0)

    result = bench.mtf()

    assert result.unavailable_reason == "No light gets through"
    assert not result.frequency.size and not result.limit_tangential.size


def ideal_lens(focal_length_mm: float, diameter_mm: float, image_distance_mm: float) -> Bench:
    bench = Bench(empty=True)
    bench.add_paraxial_lens(focal_length_mm, 100.0)
    bench.set_field(0, diameter_mm=diameter_mm)
    bench.set_image_z(100.0 + image_distance_mm)
    return bench


@pytest.mark.parametrize("name", ["scan_relay", "galilean_beam_expander"])
def test_a_collimated_output_has_no_mtf_and_every_front_end_says_why(name):
    """It was drawn as spikes under a diffraction limit that did not apply (#126)."""
    model = act508_model()
    model.state = getattr(examples, name)()
    reason = "No MTF: the output is collimated"

    result = model.compute_mtf()
    assert result.unavailable_reason == reason and not result.frequency.size
    assert model.unavailable_analyses()["mtf"] == reason
    assert DesignTools(model).get_mtf()["note"] == reason
    (axes,) = figures.draw_named_plot(model.state, "mtf").axes
    assert reason in axes.get_title() and not axes.lines
    page = build_report_html(model)  # no MTF card, and no word of it (Rob 261206)
    assert 'data-card="mtf"' not in page and reason not in page


def test_a_defocused_image_plane_keeps_its_mtf_until_it_is_far_from_any_focus():
    result = ideal_lens(200.0, 10.0, 220.0).mtf()  # the focus is 20 mm in front

    assert not result.unavailable_reason
    # The beam's width over the distance from the exit pupil (the lens) to the image plane, over
    # the wavelength: the reference sphere's, not the rays' 2 NA / wavelength (#558).
    wavelength_mm = act508_bench().state().selected_field.wavelength_nm * 1e-6
    assert result.frequency[-1] == pytest.approx(10.0 / 220.0 / wavelength_mm, rel=0.005)
    assert result.tangential[len(result.tangential) // 4] < 0.2

    # With the rays spread over half what they were leaving the lens there is no image: the
    # MTF used to be given here (Optiland's); like the PSF's, it now says why not.
    far = ideal_lens(200.0, 10.0, 300.0).mtf()
    assert far.unavailable_reason.startswith("No diffraction image: the image plane is far")
    assert not far.frequency.size


def test_a_weak_lens_has_an_mtf_at_its_focus_though_it_diverges_little():
    bench = ideal_lens(1000.0, 1.0, 1000.0)
    assert bench.collimation().is_collimated

    result = bench.mtf()
    assert not result.unavailable_reason
    np.testing.assert_allclose(result.tangential, result.limit_tangential, atol=0.03)


def test_the_two_limits_are_drawn_as_one_where_they_agree():
    round_pupil = ideal_lens(100.0, 10.0, 100.0).mtf()
    assert round_pupil.limits_agree
    assert mtf_module.MtfResult().limits_agree  # nothing to draw
