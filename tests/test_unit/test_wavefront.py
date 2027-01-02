"""The wavefront, PSF (#49) and Strehl ratio (#47), against diffraction theory."""

from dataclasses import replace

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import examples
from raycrafter.core.model import OpticalModel
from raycrafter.core.overlays import compute_annotations, exit_pupil_distance_mm
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.reference_sphere import (
    carried,
    directions_from_sphere,
    to_reference_sphere_mm,
)
from raycrafter.core.state import OpticalState
from raycrafter.core.wavefront import (
    pupil_grid,
    trace_pupil_points,
    trace_wavefronts,
)
from raycrafter.core.wavefront_results import compute_psf
from raycrafter.report import build_report_html
from tests.act508 import act508_bench, act508_model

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

    # The defocused phase is about the exit pupil's sphere, as Zemax measures it (#199), not the
    # plane waves the textbook defocus assumes: a ray 20 um off the chief ray adds s^2 / 2 R.
    assert added == pytest.approx(expected, rel=0.03)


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
    bench = act508_bench()  # ACT508-200-A, 50.8 mm across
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
def test_a_collimated_output_has_a_strehl_ratio_and_a_psf_that_is_an_angle(build):
    """Issues #114 and #596 (``test_far_field``)."""
    state = build()

    assert compute_psf(state).far_field is not None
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
    over 2 sqrt(3), which the RMS reported gets from its quadrature points (#271). The Strehl
    ratio is over the grid of rays: the RMS there is that times the spread of r^2 across its
    points."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(10000.0, 100.0)
    bench.set_field(0, diameter_mm=2.0, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(110.0)

    sweep = bench.wavefront_vs_field(max_angle_deg=1.0, points=2)

    # At the exit pupil, which is the lens (#509), the beam has radius a and curvature f.
    radius_mm, curvature_mm = 1.0, 10000.0
    x, y, _row, _column = pupil_grid(33)
    rim_waves = radius_mm**2 / (2 * curvature_mm) / (WAVELENGTH_NM * 1e-6)
    expected = rim_waves * np.std(x**2 + y**2)
    assert expected == pytest.approx(rim_waves / (2 * np.sqrt(3)), rel=0.02)
    assert sweep.collimated
    assert sweep.rms_waves[0, 0] == pytest.approx(rim_waves / (2 * np.sqrt(3)), rel=1e-4)
    marechal = np.exp(-((2.0 * np.pi * expected) ** 2))
    assert sweep.strehl[0, 0] == pytest.approx(marechal, abs=0.001)


def test_an_image_plane_far_from_focus_has_the_wavefront_but_no_psf():
    """#218: Zemax gives a wavefront map wherever the image plane is, a large defocus being a large
    error. An ideal lens of 100 mm focuses 10 mm of light 150 mm in front of a plane at z = 350:
    the wave there has the curvature of a sphere about the focus, the reference sphere that of one
    about the image (radius 250 mm, the lens being the exit pupil). The defocus is a rim of
    (a^2 / 2) (1 / 100 - 1 / 250) mm, and the RMS that of a r^2 term over the pupil. The PSF is
    refused, because the grid of rays cannot follow so steep a wavefront, and says so. The
    Strehl ratio is known only to be about 0 (#551): the spot is 1.5 mm across."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 100.0)
    bench.set_field(0, diameter_mm=10.0, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(350.0)
    rim_waves = (5.0**2 / 2.0) * (1.0 / 100.0 - 1.0 / 250.0) / (WAVELENGTH_NM * 1e-6)
    # The spread of r^2 over a filled circle. The spheres' sag has a quartic term too, 0.13 % of
    # the rim here, which the RMS is below this by (the grid's was 0.1 % below the circle's).
    expected = rim_waves / (2.0 * np.sqrt(3.0))

    psf = bench.psf()
    sweep = bench.wavefront_vs_field(max_angle_deg=1.0, points=2)

    assert psf.unavailable_reason.startswith("No diffraction image: the image plane is far from")
    assert "RMS wavefront error is given" in psf.unavailable_reason
    assert psf.rms_wavefront_waves == pytest.approx(expected, rel=2e-3)
    assert not sweep.unavailable_reason and not sweep.collimated
    assert sweep.rms_waves[0, 0] == pytest.approx(psf.rms_wavefront_waves, rel=1e-6)
    assert psf.strehl == 0.0 and psf.strehl_bound <= 0.01
    assert (sweep.strehl == 0.0).all() and (sweep.strehl_bound <= 0.01).all()
    assert any("far from any focus" in note for note in sweep.notes)


def test_a_diverging_output_has_a_wavefront_too():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(-100.0, 100.0)
    bench.set_field(0, diameter_mm=10.0)

    psf = bench.psf()
    sweep = bench.wavefront_vs_field(max_angle_deg=2.0, points=3)

    assert "far from any focus" in psf.unavailable_reason and psf.rms_wavefront_waves > 1.0
    assert not sweep.unavailable_reason and sweep.rms_waves.shape == (1, 3)
    assert np.isfinite(sweep.rms_waves).all()


def test_a_ray_that_misses_the_reference_sphere_adds_nothing_to_its_path():
    """#218: where the exit pupil is nearer the image plane than the light is wide (a relay that
    images its stop on the image plane: evaluation's ``relay_custom_spha``, pupil 1e-5 mm away,
    beam 15 mm across), the rays never meet the sphere. Zemax's OPD is then the path to the image
    plane alone, ray by ray to 0.001 waves, where a plane across each ray added 2 waves at the
    edge. A ray that meets the sphere still gets the sag, as in ``test_a_ray_beside_the_chief...``."""
    point = np.array([0.0, 0.0, 0.0])
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 3.0, 0.0]])
    # The outer ray leans outwards, so a plane across it would add its distance to the plane.
    directions = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.01, 1.0]])
    directions[2] /= np.linalg.norm(directions[2])

    near = to_reference_sphere_mm(point, positions, directions, 1.0)
    tiny = to_reference_sphere_mm(point, positions, directions, 1e-5)

    assert near[1] == pytest.approx(1.0 - np.sqrt(1.0 - 0.25), abs=1e-12)
    assert near[2] == 0.0  # 3 mm to the side of a sphere of radius 1 mm
    assert tiny == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)


def test_the_wavefront_steps_by_the_spheres_radius_where_rays_leave_the_sphere():
    """#235: with the exit pupil 1 mm from the image plane and a 10 mm beam, rays far enough
    from the chief ray's image never meet the reference sphere and get no sphere term (Zemax's
    wavefront map has the same step: twinkle_collection, about 1000 to 1700 waves). The phase
    along a fan drops by almost the radius where the rays stop meeting the sphere, against a
    smooth change of a thousandth of that between neighbouring rays. This is Zemax's wavefront,
    not an error: the RMS over such a pupil depends on where the step falls, so it is stable only
    on a fine grid."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(50.0, 100.0)
    bench.set_field(0, diameter_mm=10.0)
    bench.set_image_z(101.0)
    state = bench.state()
    radius_mm = exit_pupil_distance_mm(state)
    assert radius_mm == pytest.approx(1.0, abs=1e-6)
    fan = np.linspace(0.0, 1.0, 201)

    (wave,) = trace_pupil_points(state, [state.selected_field], fan, 0.0 * fan)

    steps = np.diff(wave.phase_mm)
    biggest = np.argmax(np.abs(steps))
    assert -radius_mm < steps[biggest] < -0.75 * radius_mm
    assert np.median(np.abs(steps)) < 0.005 * radius_mm
    assert np.sum(np.abs(steps) > 0.1 * radius_mm) == 1  # one step, not a noisy edge


def test_a_blocked_chief_ray_is_still_the_reference_of_the_wavefront():
    """#235: Zemax traces the chief ray whatever blocks it, and measures the phases from it and
    puts the reference sphere's centre at its image. RayCrafter took the mean of the rays that
    get through instead (twinkle_collection at +-10 deg: per-ray OPD 1400 waves off Zemax's, the
    map's RMS 583 against 528 waves, 510 once the reference is Zemax's). An opening that does not
    reach the beam's middle blocks the chief ray: the rays that pass have the phases they have
    with the opening taken away."""

    def state_with(opening: bool):
        bench = Bench(empty=True)
        bench.add_paraxial_lens(50.0, 100.0)
        bench.set_field(0, diameter_mm=10.0, offset_mm=2.5)
        if opening:
            bench.add_aperture(95.0, diameter_mm=3.0)
        bench.set_image_z(152.0)
        return bench.state()

    blocked, open_ = state_with(True), state_with(False)
    (wave,) = trace_wavefronts(blocked, [blocked.selected_field], 17)
    (without,) = trace_pupil_points(open_, [open_.selected_field], wave.pupil_x, wave.pupil_y)

    assert wave.some_rays_cut and wave.phase_mm.size > 50
    assert wave.phase_mm == pytest.approx(without.phase_mm, abs=1e-9)


def test_the_exit_pupil_of_a_beam_aimed_through_a_pivot_is_the_image_of_the_pivot():
    """#218: a beam with a pivot (Zemax's entrance pupil, as a ZMX import sets it) has its chief
    ray cross the axis there, so the exit pupil is the image of that point. Found on the
    ``relay_custom_spha`` of the evaluation, whose stop is on the image plane: with the chief ray
    taken through the source plane instead the pupil was 93 mm off and the wavefront 18 times
    Zemax's. An ideal lens of 100 mm at z = 100 and a pivot at z = -100 (200 mm in front of it)
    images the pivot 200 mm behind it, at z = 300: 80 mm behind a plane at z = 220."""
    state = OpticalState(elements=[make_paraxial_lens(100.0, 100.0)], image_z=220.0, source_z=0.0)
    state.fields[0].diameter_mm = 4.0
    assert exit_pupil_distance_mm(state) is None  # through z = 0, a focal length away: telecentric

    state.fields[0].pivot_z_mm = -100.0

    assert exit_pupil_distance_mm(state) == pytest.approx(-80.0, abs=0.01)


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
    tools = DesignTools(act508_model())
    tools.autofocus()

    assert tools.get_psf()["strehl"] > 0.8
    sweep = tools.get_wavefront_vs_field(max_angle_deg=2.0, points=3)
    assert len(sweep["curves"][0]["strehl"]) == 3
    page = build_report_html(act508_model())
    assert 'data-key="psf"' in page and 'data-key="wavefront_vs_field"' in page


def test_a_design_with_nothing_cut_is_traced_over_the_whole_pupil():
    """#174: the grid is laid over the light that gets through only where something is cut."""
    state = act508_bench()._state()

    (wave,) = trace_wavefronts(state, [state.selected_field], 65)

    assert not wave.some_rays_cut
    assert wave.phase_mm.size == pupil_grid(65)[0].size
    assert wave.fraction_through == 1.0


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


def test_a_ray_beside_the_chief_ray_is_carried_to_the_exit_pupils_sphere():
    """#199: its length from the image plane to a sphere of radius R about the chief ray's image
    is longer than to a plane across it by R - sqrt(R^2 - s^2), s the ray's distance from the
    chief ray's image: shorter for a virtual pupil, and the plane for an infinite radius."""
    point = np.array([0.0, 0.0, 0.0])
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.05, 0.0], [0.03, 0.0, 0.0]])
    directions = np.array([[0.0, 0.0, 1.0]] * 3)  # all along the axis, so s is x and y

    plane = to_reference_sphere_mm(point, positions, directions, float("inf"))
    real = to_reference_sphere_mm(point, positions, directions, 40.0)
    virtual = to_reference_sphere_mm(point, positions, directions, -40.0)

    assert plane == pytest.approx(0.0)
    expected = np.array([0.0, 40.0 - np.sqrt(40.0**2 - 0.05**2), 40.0 - np.sqrt(40.0**2 - 0.03**2)])
    assert real == pytest.approx(expected, abs=1e-12)
    assert virtual == pytest.approx(-expected, abs=1e-12)
    assert real[1] == pytest.approx(0.05**2 / 80.0, rel=1e-3)


def test_the_exit_pupil_is_the_same_for_a_beam_on_the_axis_offset_or_at_an_angle():
    """The pupil belongs to the design: where the lens (its front vertex, the stop) is imaged,
    a little in front of the lens's own back focal distance. Also for a beam offset or tilted
    sideways (x), as a galvo's are (#210): the x offset once left the pupil 4 mm off and the
    wavefront with it."""
    bench = good_lens()
    to_image_mm = bench.image_z_mm - 100.0

    sideways = {"offset_x_mm": 3.0, "angle_x_deg": 2.0}
    distances = []
    for settings in ({}, {"offset_mm": 3.0}, {"angle_deg": 2.0}, {"offset_x_mm": 3.0}, sideways):
        bench.set_field(0, **settings)
        distances.append(exit_pupil_distance_mm(bench.state()))

    assert distances == pytest.approx([distances[0]] * 5, abs=0.05)
    assert 0.95 * to_image_mm < distances[0] < to_image_mm


def folded_relay(angle_deg: float) -> Bench:
    """Two AC254-100-A with a rectangular fold mirror between them (evaluation's
    ``fold_one_up``), a 4 mm beam at 555 nm at ``angle_deg``, focused for the axis."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", 100.0)
    bench.add_mirror(
        z_mm=260.0, incidence_deg=45.0, turn_deg=90.0, shape="rectangle",
        diameter_mm=25.4, width_mm=25.0, length_mm=40.0,
    )  # fmt: skip
    bench.add_lens("AC254-100-A", 420.0)
    bench.set_field(0, diameter_mm=4.0, wavelength_nm=555.0, angle_deg=angle_deg)
    bench.set_image_z(608.4080477468585)
    return bench


def test_a_fold_relay_at_two_degrees_has_zemaxs_wavefront_and_the_exact_mtf():
    """#199: the 2 degree field of evaluation's ``fold_one_up`` (a lens rim cuts the pupil, the
    spot is 50 um across): Zemax's RMS wavefront from its Wavefront Map is 0.347 waves. With plane
    waves at the image point (no exit pupil sphere) RayCrafter gave 0.392.

    The MTF is an exact scalar one (#580; evaluation #266's review): the field rebuilt on the
    exit pupil's plane from Zemax's rays of the same relay with two mirrors (``fold_periscope``),
    cut there by the lens rim, propagated to the image by its plane-wave spectrum. It has no
    reference sphere and no weight per ray. Zemax's Huygens PSF, which counts every ray the same,
    transforms to 0.122 / 0.023 / 0.025 tangentially and 0.322 / 0.058 / 0.027 sagittally, up to
    0.010 from it; its FFT MTF follows the rays' own angles (0.0835 / 0.0390 / 0.0145 and
    0.352 / 0.052 / 0.026), as RayCrafter's did before #558. (The rim's own diffraction, 180 mm
    before the image, is in none of these.)"""
    bench = folded_relay(2.0)

    mtf = bench.mtf(frequencies=[10.0, 20.0, 40.0])
    rms_waves = bench.psf().rms_wavefront_waves

    assert rms_waves == pytest.approx(0.347, abs=0.01)
    assert mtf.tangential == pytest.approx([0.1304, 0.0163, 0.0251], abs=0.003)
    assert mtf.sagittal == pytest.approx([0.3259, 0.0677, 0.0295], abs=0.003)


def test_the_wavelets_of_the_psf_go_from_the_spheres_points_to_the_chief_rays_image():
    """#198: each ray's wavelet reaches the image from where it meets the reference sphere, along
    the line to the chief ray's image, not along the ray's own direction (they differ by the
    ray's transverse aberration over the pupil distance); a plane, or a miss, keeps the ray's."""
    point = np.array([0.0, 0.0, 0.0])
    radius = 40.0
    # A ray 0.05 mm to the side of the image that runs along z, beside one that is aimed at it.
    aimed = np.array([0.0, 0.0, 1.0])
    positions = np.array([[0.0, 0.05, 0.0], [0.0, 0.05, 0.0], [0.0, 0.05, 0.0]])
    directions = np.array([aimed, [0.0, -0.001, 1.0], [0.0, 0.0, 1.0]])
    directions[1] /= np.linalg.norm(directions[1])

    real = directions_from_sphere(point, positions, directions, radius)
    virtual = directions_from_sphere(point, positions, directions, -radius)
    plane = directions_from_sphere(point, positions, directions, float("inf"))

    assert plane == pytest.approx(directions)
    assert np.linalg.norm(real, axis=1) == pytest.approx(1.0)
    # The rays 0 and 2 run alike and cross the sphere at the same place, so they share a wavelet;
    # the one that leans towards the axis crosses it a little nearer in.
    assert real[0] == pytest.approx(real[2])
    sphere_point = np.array([0.0, 0.05, -np.sqrt(radius**2 - 0.05**2)])
    assert real[0] == pytest.approx(-sphere_point / radius)
    assert real[0][1] < 0.0 < real[0][2]  # towards the axis: not along the ray
    assert real[1][1] != pytest.approx(real[0][1], abs=1e-6)
    # For a virtual pupil the sphere is met beyond the image, and the wave is still going forward.
    assert virtual[0] == pytest.approx(real[0] * np.array([1.0, -1.0, 1.0]))
    far = directions_from_sphere(point, positions, directions, 0.01)  # the sphere is missed
    assert far == pytest.approx(directions)
    assert directions_from_sphere(point, positions, directions, -0.0) == pytest.approx(directions)


def test_the_psf_of_a_fold_relay_at_two_degrees_is_zemaxs_with_its_even_weights(monkeypatch):
    """#198: Zemax's Huygens PSF of the 2 degree field of evaluation's ``fold_periscope`` and
    ``fold_out_of_plane`` (an even number of mirrors: after one mirror its pupil sphere has the
    wrong sign, so ``fold_one_up`` is not a fair test), 4 um apart along the line through its
    peak, 32 to 88 um from the chief ray's image. Strehl 0.0887 on its grid. The image of the
    sum over the rays' own directions peaked 8 um too near the axis and 0.025 lower there.

    Zemax counts every ray the same, so this test does too: it checks the waves. With the
    weights that conserve energy (#580) the Strehl ratio is 0.095, where the exact field of
    the test above, cut the same way, gives 0.0961."""
    bench = folded_relay(2.0)
    assert bench.psf().strehl == pytest.approx(0.0961, abs=0.0015)
    assert bench.psf().peak_um[1] == pytest.approx(68.0, abs=4.0)

    monkeypatch.setattr(PupilWave, "_whole_cell_weights", property(lambda wave: wave.amplitude))
    state = bench.state()
    (wave,) = trace_wavefronts(state, [state.selected_field], 65)
    zemax = np.array(
        [0.016, 0.027, 0.045, 0.065, 0.081, 0.088, 0.086, 0.083, 0.085, 0.089, 0.085, 0.070,
         0.049, 0.032, 0.025]
    )  # fmt: skip

    ours = wave.intensity(np.array([0.0]), np.arange(8, 23) * 4e-3)[:, 0]

    assert ours == pytest.approx(zemax, abs=0.004)
    assert ours.max() == pytest.approx(0.0887, abs=0.003)


def test_a_psf_on_a_grid_reads_its_strehl_ratio_from_the_pixels_as_zemaxs_huygens_psf_does():
    """#198: the 1 mm field of evaluation's ``cut_cone_object_point``. Its PSF peak, 0.172, lies
    0.9 um from the chief ray's image; Zemax's Huygens PSF on 2 um pixels centred on that image
    reads 0.133 as its Strehl ratio (and has our pixel values: 0.133, 0.114 next to it). On finer
    pixels the largest one is the peak."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", 400.0)
    bench.set_finite_object()
    bench.set_source_z(0.0)
    bench.set_field(0, height_y_mm=1.0, numerical_aperture=0.04, wavelength_nm=555.0)
    bench.set_image_z(536.2874251401599)

    coarse = bench.psf(pixel_um=2.0)
    fine = bench.psf(pixel_um=0.1)

    assert bench.psf().strehl_on_grid != bench.psf().strehl_on_grid  # NaN: no grid asked for
    assert coarse.strehl == pytest.approx(0.172, abs=0.002)
    assert coarse.strehl_on_grid == pytest.approx(0.133, abs=0.002)
    assert coarse.intensity.shape == (128, 128)
    assert coarse.intensity[64, 64] == pytest.approx(0.1334, abs=0.002)  # at the chief ray
    assert coarse.intensity[65, 64] == pytest.approx(0.114, abs=0.003)  # 2 um further along y
    assert fine.strehl_on_grid == pytest.approx(coarse.strehl, abs=0.002)


def _scanned_beam_expander(source_to_scanner_mm: float) -> Bench:
    """A scanner, then two lenses that send the beam on nearly collimated, aberrated."""
    bench = Bench(empty=True)
    bench.add_scanner("GVS001", z_mm=800.0)
    bench.add_lens("AC254-100-A", front_z_mm=896.0)
    bench.add_lens("AC254-100-A", front_z_mm=1096.0)
    bench.set_source_z(800.0 - source_to_scanner_mm)
    bench.set_image_z(1300.0)
    for index in range(len(bench.fields)):
        bench.set_field(index, diameter_mm=5.0)
    return bench


def test_a_scanned_beams_wavefront_does_not_depend_on_the_source_or_the_selected_field():
    """Its exit pupil is the image of the scanner. For the scanner at rest it was that of the source
    plane, so moving a collimated source changed the wavefront (review of 0.1.6)."""
    distances, rms = [], []
    for source_to_scanner_mm in (10.0, 700.0):
        bench = _scanned_beam_expander(source_to_scanner_mm)
        rest = next(n for n, each in enumerate(bench.fields) if not any(each.scan_angles_deg))
        for selected in range(len(bench.fields)):
            bench.select_field(selected)
            state = bench.state()
            distances.append(exit_pupil_distance_mm(state))
            wave = trace_wavefronts(state, [state.fields[rest]], 65)[0]
            if wave.is_collimated:
                wave = wave.against_plane_wave()
            rms.append(wave.rms_waves)
    assert len(distances) >= 6
    assert distances == pytest.approx([distances[0]] * len(distances), rel=1e-5)
    assert rms == pytest.approx([rms[0]] * len(rms), rel=1e-5)

    overlays = compute_annotations(state)
    (pupil,) = (plane for plane in overlays.planes if plane.kind == "exit_pupil")
    assert distances[0] == pytest.approx(state.image_z - pupil.z_mm, rel=1e-3)


def test_a_wave_carried_to_another_plane_is_the_one_traced_to_it():
    model = OpticalModel(empty=True)
    model.add_lens("AC254-100-A", "Thorlabs")
    model.set_field_values(0, {"diameter_mm": 5.0, "angle_deg": 4.0})
    state = model.state
    (here,) = trace_wavefronts(state, state.fields, 33, quadrature=True)
    moved = replace(state, image_z=state.image_z + 20.0)
    (there,) = trace_wavefronts(moved, state.fields, 33, quadrature=True)
    found = carried(here, 20.0)
    assert found.phase_mm == pytest.approx(there.phase_mm, abs=1e-9)
    assert found.wavelet_l == pytest.approx(there.wavelet_l, abs=1e-12)
    assert found.rms_waves == pytest.approx(there.rms_waves, rel=1e-6)
    assert here.refocused(20.0).rms_waves != pytest.approx(there.rms_waves, rel=0.05)
