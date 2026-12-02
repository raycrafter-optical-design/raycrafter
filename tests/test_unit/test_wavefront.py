"""The wavefront, PSF (#49) and Strehl ratio (#47), against diffraction theory."""

from dataclasses import replace

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import examples
from raycrafter.core.model import OpticalModel
from raycrafter.core.wavefront import (
    compute_psf,
    pupil_grid,
    trace_wavefronts,
)
from raycrafter.report import build_report_html

WAVELENGTH_NM = 587.6


def good_lens() -> Bench:
    """An achromat with a narrow beam, focused: as good as diffraction allows."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", 100.0)
    bench.set_field(0, diameter_mm=4.0, wavelength_nm=WAVELENGTH_NM)
    bench.autofocus()
    return bench


def wave_of(bench: Bench, samples: int = 129):
    state = bench.state()
    (wave,) = trace_wavefronts(state, [state.selected_field], samples)
    return wave


def test_a_perfect_psf_has_its_first_dark_ring_at_the_airy_radius():
    wave = wave_of(good_lens())
    strehl, (x, y) = wave.strehl()
    offsets = np.linspace(0.0, 1.5 * wave.airy_radius_mm, 1500)

    profile = wave.intensity(x + offsets, np.array([y]))[0]

    first_dark = offsets[np.flatnonzero(np.diff(profile) > 0)[0]]
    assert first_dark == pytest.approx(wave.airy_radius_mm, rel=0.01)
    # 0.61 wavelength / NA, with NA = half the beam over the focal length.
    assert wave.airy_radius_mm == pytest.approx(0.61 * WAVELENGTH_NM * 1e-6 / 0.02, rel=0.01)
    assert profile[0] == pytest.approx(strehl, rel=1e-3) and strehl > 0.999


def test_defocus_adds_the_wavefront_error_theory_gives():
    bench = good_lens()
    focused = wave_of(bench)
    shift_mm = 1.0
    bench.set_image_z(bench.image_z_mm + shift_mm)
    defocused = wave_of(bench)

    numerical_aperture = focused.numerical_aperture
    # Defocus: peak to valley dz NA^2 / 2, RMS that over 2 sqrt(3).
    expected = shift_mm * numerical_aperture**2 / (4.0 * np.sqrt(3.0)) / (WAVELENGTH_NM * 1e-6)
    added = np.sqrt(defocused.rms_waves**2 - focused.rms_waves**2)

    assert added == pytest.approx(expected, rel=0.01)


def test_a_small_error_follows_the_marechal_relation():
    bench = good_lens()
    bench.set_image_z(bench.image_z_mm + 0.5)
    wave = wave_of(bench)

    strehl, _peak = wave.strehl()

    assert 0.85 < strehl < 0.95
    assert strehl == pytest.approx(np.exp(-((2.0 * np.pi * wave.rms_waves) ** 2)), abs=0.01)


@pytest.mark.parametrize("vergence_dioptres", [-5.0, 5.0])
def test_a_diverging_or_converging_beam_is_still_one_wavefront(vergence_dioptres):
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", 200.0)
    bench.set_field(0, diameter_mm=4.0, vergence_dioptres=vergence_dioptres)
    bench.autofocus()

    assert bench.psf().strehl > 0.99


@pytest.mark.parametrize("vergence_dioptres", [-10.0, -5.0, 5.0])
def test_a_beams_wavefront_does_not_depend_on_where_the_design_is_on_the_axis(
    vergence_dioptres,
):
    """A diverging beam's virtual point may lie beyond where the rays are launched."""
    strehls = []
    for lens_z_mm in (30.0, 150.0, 400.0):
        bench = Bench(empty=True)
        bench.add_lens("AC254-050-A", lens_z_mm)
        bench.set_field(0, diameter_mm=4.0, vergence_dioptres=vergence_dioptres)
        bench.autofocus()
        strehls.append(bench.psf().strehl)

    assert strehls[0] > 0.9
    assert strehls[1:] == pytest.approx([strehls[0]] * 2, abs=0.002)


def test_a_hardly_diverging_beam_is_as_good_as_a_plane_one():
    plane = good_lens()
    plane.set_field(0, angle_deg=2.0)
    expected = plane.psf().strehl

    plane.set_field(0, vergence_dioptres=-1e-12)

    assert plane.psf().strehl == pytest.approx(expected, abs=0.001)


def test_an_object_point_gives_a_psf_too():
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", 200.0)
    bench.set_finite_object()
    bench.lock_source_gap(False)
    bench.set_source_z(0.0)
    bench.set_field(0, numerical_aperture=0.01)
    bench.autofocus()

    assert bench.psf().strehl > 0.99


def test_a_fields_offset_is_respected():
    """Issue #49: an off-centre beam goes through other parts of the lens."""
    bench = Bench()  # ACT508-200-A, 50.8 mm across
    bench.autofocus()
    centred = bench.psf()
    bench.set_field(0, offset_mm=18.0)

    offset = bench.psf()

    assert offset.rms_wavefront_waves > 10.0 * centred.rms_wavefront_waves


def test_the_psf_picture_is_normalised_to_a_perfect_peak():
    result = good_lens().psf()

    assert result.intensity.shape == (result.y_um.size, result.x_um.size)
    assert result.intensity.max() == pytest.approx(result.strehl, rel=0.02)
    assert result.x_um[0] < -4.0 * result.airy_radius_um < 0.0 < result.x_um[-1]


def test_strehl_falls_off_the_axis_and_matches_the_psf_on_it():
    bench = good_lens()
    bench.add_field(wavelength_nm=486.0)

    sweep = bench.wavefront_vs_field(0, max_angle_deg=10.0, points=6)

    assert sweep.wavelengths_nm == [486.0, WAVELENGTH_NM]
    green = sweep.strehl[1]
    assert green[0] == pytest.approx(bench.psf(0).strehl, abs=0.002)
    assert np.all(np.diff(green) < 0.0) and green[-1] < 0.2
    assert np.all(np.diff(sweep.rms_waves[1]) > 0.0)
    assert not sweep.notes


def test_a_badly_aberrated_system_gives_no_false_strehl():
    bench = Bench(empty=True)
    bench.add_lens("LA1509", 100.0)  # a singlet filled with a wide beam
    bench.set_field(0, diameter_mm=25.0)
    bench.autofocus()

    result = bench.psf()

    assert result.rms_wavefront_waves > 1.0
    assert not result.strehl > 0.1  # tiny, or not given


@pytest.mark.parametrize("build", [examples.scan_relay, examples.galilean_beam_expander])
def test_a_collimated_output_has_no_psf_but_a_strehl_ratio(build):
    """Issue #114."""
    state = build()

    assert compute_psf(state).unavailable_reason.startswith(
        "No diffraction image: the output is collimated"
    )
    bench = Bench(empty=True)
    bench._tools.model.state = replace(state)
    sweep = bench.wavefront_vs_field(max_angle_deg=2.0, points=3)
    assert not sweep.unavailable_reason and sweep.collimated
    assert np.all(np.isfinite(sweep.rms_waves)) and np.all(sweep.strehl[:, 0] > 0.8)


def paraxial_expander() -> Bench:
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 100.0)
    bench.add_paraxial_lens(50.0, 250.0)
    bench.set_field(0, diameter_mm=10.0, wavelength_nm=WAVELENGTH_NM)
    return bench


def test_an_ideal_beam_expander_has_a_perfect_wavefront_on_and_off_the_axis():
    sweep = paraxial_expander().wavefront_vs_field(max_angle_deg=2.0, points=3)

    assert sweep.collimated
    assert sweep.rms_waves[0] == pytest.approx(0.0, abs=1e-4)
    assert sweep.strehl[0] == pytest.approx(1.0, abs=1e-4)


def test_a_weak_lens_leaves_the_defocus_theory_gives_against_a_plane_wave():
    """A collimated beam of radius a through a lens of long focal length f leaves with a
    parabolic wavefront, a^2 / 2f from centre to rim. Its RMS over a filled circle is that
    over 2 sqrt(3); over the grid of rays, that times the spread of r^2 across its points."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(10000.0, 100.0)
    bench.set_field(0, diameter_mm=2.0, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(110.0)

    sweep = bench.wavefront_vs_field(max_angle_deg=1.0, points=2)

    # On the image plane, 10 mm on, the beam has radius a (1 - d / f) and curvature f - d.
    radius_mm, curvature_mm = 1.0 * (1.0 - 10.0 / 10000.0), 10000.0 - 10.0
    x, y, _row, _column = pupil_grid(33)
    rim_waves = radius_mm**2 / (2 * curvature_mm) / (WAVELENGTH_NM * 1e-6)
    expected = rim_waves * np.std(x**2 + y**2)
    assert expected == pytest.approx(rim_waves / (2 * np.sqrt(3)), rel=0.02)
    assert sweep.collimated
    assert sweep.rms_waves[0, 0] == pytest.approx(expected, rel=0.001)
    marechal = np.exp(-((2.0 * np.pi * expected) ** 2))
    assert sweep.strehl[0, 0] == pytest.approx(marechal, abs=0.001)


def test_a_diverging_output_has_neither():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(-100.0, 100.0)
    bench.set_field(0, diameter_mm=10.0)

    assert "far from any focus" in bench.psf().unavailable_reason
    sweep = bench.wavefront_vs_field(max_angle_deg=2.0, points=3)
    assert "not collimated" in sweep.unavailable_reason and sweep.strehl.size == 0


def test_no_light_and_no_lens_give_reasons():
    assert "No lens" in Bench(empty=True).psf().unavailable_reason
    bench = good_lens()
    bench.set_field(0, offset_mm=100.0)
    assert "No light" in bench.psf().unavailable_reason


def test_the_grid_covers_the_unit_pupil():
    x, y, row, column = pupil_grid(33)

    assert np.all(x**2 + y**2 <= 1.0 + 1e-9)
    assert x.size == pytest.approx(np.pi / 4.0 * 32**2, rel=0.02)
    assert row.max() == column.max() == 32


def test_the_agent_tools_and_the_report():
    tools = DesignTools(OpticalModel())
    tools.autofocus()

    assert tools.get_psf()["strehl"] > 0.8
    sweep = tools.get_wavefront_vs_field(max_angle_deg=2.0, points=3)
    assert len(sweep["curves"][0]["strehl"]) == 3
    page = build_report_html(OpticalModel())
    assert 'data-key="psf"' in page and 'data-key="wavefront_vs_field"' in page


def test_a_design_with_nothing_cut_is_traced_over_the_whole_pupil_as_before():
    """#174: the grid is laid over the light that gets through only where something is cut;
    the numbers of the default bench are those it gave before (recorded from the old code)."""
    state = Bench()._state()

    (wave,) = trace_wavefronts(state, [state.selected_field], 65)
    result = compute_psf(state)
    mtf = Bench().mtf()

    assert not wave.some_rays_cut
    assert wave.phase_mm.size == pupil_grid(65)[0].size
    assert wave.fraction_through == 1.0
    assert result.strehl == pytest.approx(0.038891271061344886, abs=1e-9)
    assert result.rms_wavefront_waves == pytest.approx(0.45376892372326316, abs=1e-9)
    assert result.intensity.sum() == pytest.approx(40.59891511194614, abs=1e-9)
    assert mtf.frequency[-1] == pytest.approx(90.12786154223886, abs=1e-9)
    assert mtf.tangential[30] == pytest.approx(0.04009899623568988, abs=1e-9)


def test_a_cut_beam_is_sampled_over_the_light_that_gets_through():
    """#174: a rim that passes a third of the beam's width leaves a grid of rays nearly all of
    which get through, brighter rays where the beam is, and the share of the light kept."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-200-A", front_z_mm=100.0)
    bench.add_aperture(60.0, 8.0)
    bench.set_field(0, diameter_mm=24.0, wavelength_nm=WAVELENGTH_NM)
    bench.autofocus()
    state = bench.state()

    (wave,) = trace_wavefronts(state, [state.selected_field], 65)

    assert wave.some_rays_cut
    assert wave.phase_mm.size > 0.7 * pupil_grid(65)[0].size
    assert wave.fraction_through == pytest.approx((4.0 / 12.0) ** 2, rel=0.02)
