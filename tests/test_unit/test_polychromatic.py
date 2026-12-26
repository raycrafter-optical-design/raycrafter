"""Light of several wavelengths together (#89), against theory and Optiland."""

import numpy as np
import pytest
from optiland.materials import Material

from raycrafter.api import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import mtf as mtf_module
from raycrafter.core import mtf_pupil
from raycrafter.core.analysis import trace_fast
from raycrafter.core.model import OpticalModel
from raycrafter.core.mtf import compute_mtf
from raycrafter.core.polychromatic import (
    ONE_WAVELENGTH_NOTE,
    compute_focal_shift,
    compute_polychromatic_mtf,
    compute_polychromatic_spot,
)
from raycrafter.core.wavefront import trace_wavefronts
from raycrafter.report import build_report_html

F_LINE_NM, D_LINE_NM, C_LINE_NM = 486.1, 587.6, 656.3


def colour_bench(part: str, diameter_mm: float, wavelengths=(F_LINE_NM, D_LINE_NM, C_LINE_NM)):
    """One lens and a beam of this width at each wavelength, focused at the first of them."""
    bench = Bench(empty=True)
    bench.add_lens(part, 100.0)
    bench.set_field(0, diameter_mm=diameter_mm, wavelength_nm=wavelengths[0])
    for wavelength in wavelengths[1:]:
        bench.add_field(diameter_mm=diameter_mm, wavelength_nm=wavelength)
    bench.select_field(0)
    bench.autofocus()
    return bench


def ideal_mtf(frequency: np.ndarray, cutoff: float) -> np.ndarray:
    """The MTF of a perfect circular pupil."""
    ratio = np.clip(frequency / cutoff, 0.0, 1.0)
    return (2 / np.pi) * (np.arccos(ratio) - ratio * np.sqrt(1 - ratio**2))


def test_a_singlets_focus_shifts_by_its_focal_length_over_its_abbe_number():
    state = colour_bench("LA1509-A", 1.0).state()  # N-BK7, a narrow beam
    glass = Material("N-BK7")
    index = {
        wavelength: float(np.ravel(glass.n(wavelength / 1000.0))[0])
        for wavelength in (F_LINE_NM, D_LINE_NM, C_LINE_NM)
    }
    abbe_number = (index[D_LINE_NM] - 1) / (index[F_LINE_NM] - index[C_LINE_NM])
    state.selected_field_index = 1  # the focal length at the d line
    focal_length = trace_fast(state).summary.effective_focal_length

    result = compute_focal_shift(state, field_index=0)

    assert result.design_wavelengths_nm == [F_LINE_NM, D_LINE_NM, C_LINE_NM]
    blue, _green, red = result.design_shift_mm
    assert blue < red  # blue focuses nearer the lens
    assert result.spread_mm == pytest.approx(red - blue)
    assert result.spread_mm == pytest.approx(focal_length / abbe_number, rel=0.03)
    assert np.all(np.diff(result.shift_mm) > 0)  # a singlet: steadily with wavelength


def test_an_achromat_brings_the_colours_much_closer_together():
    singlet = compute_focal_shift(colour_bench("LA1509-A", 4.0).state())
    achromat = compute_focal_shift(colour_bench("AC254-100-A", 4.0).state())

    assert achromat.spread_mm < 0.1 * singlet.spread_mm


def test_the_combined_spot_adds_each_wavelengths_size_and_its_distance_from_the_middle():
    bench = colour_bench("AC254-100-A", 10.0)
    bench.set_field(0, angle_deg=3.0)
    state = bench.state()
    for light in state.fields:
        light.angle_deg = 3.0

    result = compute_polychromatic_spot(state)

    rays = np.array([each.x_um.size for each in result.wavelengths])
    squares = [
        each.rms_radius_um**2 + each.centroid_um[0] ** 2 + each.centroid_um[1] ** 2
        for each in result.wavelengths
    ]
    assert result.rms_radius_um == pytest.approx(np.sqrt(np.average(squares, weights=rays)))
    assert result.lateral_colour_um > 0.1
    centroids = [each.centroid_um[1] for each in result.wavelengths]
    assert result.lateral_colour_um == pytest.approx(np.ptp(centroids), rel=1e-3)


def test_one_wavelength_gives_the_ordinary_spot_and_says_so():
    state = colour_bench("AC254-100-A", 10.0, wavelengths=(D_LINE_NM,)).state()

    result = compute_polychromatic_spot(state)

    assert result.rms_radius_um == pytest.approx(trace_fast(state).spot.rms_radius * 1000.0)
    assert result.lateral_colour_um == 0.0
    assert result.notes == [ONE_WAVELENGTH_NOTE]


def test_a_narrow_beam_has_the_mtf_of_a_perfect_circular_pupil():
    state = colour_bench("AC254-100-A", 4.0, wavelengths=(D_LINE_NM,)).state()

    result = compute_polychromatic_mtf(state)

    # The cutoff is 2 NA / wavelength, with NA = half the beam over the focal length.
    assert result.frequency[-1] == pytest.approx(0.04 / (D_LINE_NM * 1e-6), rel=0.01)
    expected = ideal_mtf(result.frequency, result.frequency[-1])
    for curve in (result.limit_tangential, result.limit_sagittal, result.tangential):
        assert curve == pytest.approx(expected, abs=0.005)


@pytest.mark.parametrize("angle_deg", [0.0, 2.0])
def test_with_one_wavelength_it_is_the_mtf_tab(angle_deg):
    """One method (#174); ``test_mtf`` checks it against Optiland's."""
    bench = colour_bench("AC254-100-A", 10.0, wavelengths=(D_LINE_NM,))
    bench.set_field(0, angle_deg=angle_deg)
    state = bench.state()

    ours, tab = compute_polychromatic_mtf(state), compute_mtf(state)

    assert tab.frequency.size == mtf_module.MTF_FREQUENCIES
    for name in ("frequency", "tangential", "sagittal", "limit_tangential", "limit_sagittal"):
        assert getattr(tab, name) == pytest.approx(getattr(ours, name), abs=1e-12)


def test_the_polychromatic_mtf_of_foci_apart_is_below_that_of_its_best_wavelength():
    bench = colour_bench("LA1509-A", 5.0)
    state = bench.state()
    alone = colour_bench("LA1509-A", 5.0, wavelengths=(F_LINE_NM,)).state()

    together, blue = compute_polychromatic_mtf(state), compute_polychromatic_mtf(alone)

    assert together.wavelengths_nm == [F_LINE_NM, D_LINE_NM, C_LINE_NM]
    assert np.interp(30.0, together.frequency, together.tangential) < 0.7 * np.interp(
        30.0, blue.frequency, blue.tangential
    )


def test_two_wavelengths_landing_apart_cancel_where_their_fringes_are_out_of_step():
    """Lateral colour: two equal patterns a distance d apart have |cos(pi f d)| times the
    contrast of one."""
    state = colour_bench("AC254-100-A", 4.0, wavelengths=(D_LINE_NM,)).state()
    (wave,) = trace_wavefronts(state, [state.selected_field], 129)
    apart_mm = 0.02
    frequency = np.linspace(0.0, 40.0, mtf_module.MTF_FREQUENCIES)
    here = mtf_pupil.resampled_pupil(
        mtf_pupil.PupilSurface(wave, wave.chief_point_mm), frequency[1]
    )
    # The same wavefront, but tilted so that its image is apart_mm further along y.
    wave.phase_mm = wave.phase_mm - apart_mm * wave.cosine_m
    there = mtf_pupil.resampled_pupil(
        mtf_pupil.PupilSurface(wave, wave.chief_point_mm), frequency[1]
    )

    one, _ = mtf_module._transfer(here, axis=0)
    both = 0.5 * (one + mtf_module._transfer(there, axis=0)[0])

    assert np.abs(both) == pytest.approx(
        np.abs(one) * np.abs(np.cos(np.pi * frequency * apart_mm)), abs=0.005
    )


def test_what_cannot_be_given_says_why():
    empty = Bench(empty=True).state()
    for compute in (compute_polychromatic_spot, compute_focal_shift, compute_polychromatic_mtf):
        assert compute(empty).unavailable_reason == "No lens on the bench"
        with pytest.raises(IndexError):
            compute(empty, field_index=3)

    collimated = Bench(empty=True)
    collimated.add_lens("AC254-100-A", 100.0)
    collimated.add_lens("AC254-100-A", 300.0)
    state = collimated.state()
    state.image_z = 600.0
    assert compute_polychromatic_mtf(state).unavailable_reason

    with pytest.raises(ValueError, match="points"):
        compute_focal_shift(colour_bench("AC254-100-A", 4.0).state(), points=1)


def test_scripts_agents_and_the_report_have_the_colour_analyses():
    bench = colour_bench("AC254-100-A", 4.0)
    assert bench.polychromatic_spot(1).field_index == 1
    assert bench.polychromatic_mtf().frequency.size == mtf_module.MTF_FREQUENCIES
    assert bench.focal_shift(points=5).wavelengths_nm.size == 6  # the d line added

    model = OpticalModel()
    model.state = bench.state()
    tools = DesignTools(model)
    assert tools.get_polychromatic_spot()["rms_radius_um"] > 0
    assert len(tools.get_polychromatic_mtf()["tangential"]) == 11
    assert tools.get_focal_shift()["spread_mm"] > 0

    page = build_report_html(model)
    for key in ("colour_spot", "colour_mtf", "focal_shift"):
        assert f'data-key="{key}"' in page
    one_colour = colour_bench("AC254-100-A", 4.0, wavelengths=(D_LINE_NM,))
    model.state = one_colour.state()
    assert 'data-key="colour_mtf"' not in build_report_html(model)


def test_the_colour_spot_plots_only_the_drawn_rays():
    """#414: with spider vanes, a spot's measuring rays include points with negative weights
    over the vanes' shadows. The colour spot plots only its drawn rays, none of them in that
    shadow (72 of 450 plotted points were), and its numbers still come from the measuring
    rays."""
    from tests.vane_references import vaned_bench

    bench = vaned_bench("off-centre hub")
    spot = bench.spots()[0]
    assert (spot.weight < 0.0).any()  # the vanes' shadows are taken off
    result = bench.polychromatic_spot()
    (only,) = result.wavelengths
    assert only.x_um.size == only.y_um.size == int(spot.drawn.sum())
    assert (spot.weight[spot.drawn] >= 0.0).all()
    plotted_from_centre = np.column_stack([only.x_um, only.y_um])
    drawn = np.column_stack([spot.drawn_position_x, spot.drawn_position_y]) * 1000.0
    offset = drawn - plotted_from_centre  # the combined centroid, the same for every ray
    assert np.allclose(offset, offset[0])
    assert result.rms_radius_um == pytest.approx(spot.rms_radius * 1000.0, rel=1e-9)
