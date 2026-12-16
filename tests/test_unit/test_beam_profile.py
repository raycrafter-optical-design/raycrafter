"""The beam profile (#133), against integrals of a Gaussian worked out by hand."""

import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core import (
    OpticalModel,
    analysis,
    focus_curves,
    plot_geometry,
    polychromatic,
    wavefront_results,
)
from raycrafter.core.beam_profile import (
    gaussian_diffraction_limit,
    mirror_power_shares,
    ray_weights,
    root_of_mean_square,
)
from raycrafter.core.detector import pupil_points
from raycrafter.core.field_sweep import compute_back_aperture, compute_rms_vs_field
from raycrafter.core.image_simulation import scene_lighting
from raycrafter.core.plot_geometry import beam_profile_text, power_curves
from raycrafter.core.project_file import ProjectFileError, project_from_dict, project_to_dict
from raycrafter.core.spot_pupil import spot_pupil
from raycrafter.core.state import (
    BeamField,
    BeamProfile,
    ObjectPoint,
    state_from_dict,
    state_to_dict,
)
from raycrafter.core.wavefront import PupilWave, pupil_grid
from raycrafter.report import html_report
from tests.act508 import act508_bench, act508_model

LENS_Z = 200.0


def inside(radius_over_edge: float) -> float:
    """The share of a beam's light (cut off at its 1/e^2 radius) inside a circle: the issue's
    1 - exp(-2 a^2 / w^2), over that of the whole cut beam."""
    return (1.0 - math.exp(-2.0 * radius_over_edge**2)) / (1.0 - math.exp(-2.0))


def paraxial_model(beam_mm: float = 10.0, defocus_mm: float = 0.0) -> OpticalModel:
    """A Gaussian beam into an ideal 100 mm lens, the image plane near its focus."""
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(100.0, LENS_Z, 50.0))
    model.state.fields = [BeamField(diameter_mm=beam_mm)]
    model.state.image_z = LENS_Z + 100.0 + defocus_mm
    model.set_beam_profile("gaussian")
    return model


def test_a_ray_is_as_bright_as_the_gaussian_at_its_place():
    model = paraxial_model()
    x, y = np.array([0.0, 1.0, 0.6]), np.array([0.0, 0.0, 0.8])
    weights = ray_weights(model.state, model.state.fields[0], x, y)
    assert weights == pytest.approx([1.0, math.exp(-2.0), math.exp(-2.0)])
    point = ObjectPoint()
    assert ray_weights(model.state, point, x, y) == pytest.approx([1.0, 1.0, 1.0])
    model.set_beam_profile("uniform")
    assert ray_weights(model.state, model.state.fields[0], x, y) == pytest.approx([1.0] * 3)


@pytest.mark.parametrize("detector_diameter_mm", [0.2, 0.5, 0.8])
def test_the_light_on_a_detector_out_of_focus(detector_diameter_mm):
    # 10 mm of beam, 10 mm past the focus of a 100 mm lens: a disc 1 mm across.
    model = paraxial_model(defocus_mm=10.0)
    model.set_detector(diameter_mm=detector_diameter_mm)
    (light,) = model.compute_detector()
    assert light.fraction == pytest.approx(inside(detector_diameter_mm / 1.0), abs=2e-3)


@pytest.mark.parametrize("aperture_mm", [3.0, 6.0, 9.0])
def test_the_light_inside_an_aperture_and_through_it(aperture_mm):
    model = paraxial_model()
    model.insert_element(model.make_aperture(LENS_Z - 20.0, aperture_mm))
    model.set_back_aperture(0)
    expected = inside(aperture_mm / 10.0)
    result = compute_back_aperture(model.state, max_angle_deg=0.5, points=3)
    # 500 rays count a sharp edge to a few parts in a thousand.
    assert result.field_footprints[0].fraction_inside == pytest.approx(expected, abs=6e-3)
    assert model.compute_vignetting(0.5, 2).transmitted[0] == pytest.approx(expected, abs=6e-3)
    assert result.mirror_share.size == 0  # no mirror
    ((name, values, _colour, _dashed),) = power_curves(result)
    assert name == "inside the back aperture"
    assert values[1] == pytest.approx(100.0 * expected, abs=0.6)


def test_the_spot_of_a_gaussian_beam_is_its_weighted_rms():
    model = paraxial_model(defocus_mm=10.0)
    spot = model.trace_fast().spot
    radius = np.hypot(spot.position_x, spot.position_y) / 0.5  # over the disc's radius
    weight = np.exp(-2.0 * radius**2) * spot_pupil().area
    assert spot.rms_radius == pytest.approx(0.5 * math.sqrt(np.average(radius**2, weights=weight)))
    # A disc's RMS radius is 0.707 of its radius when even, 0.586 under this Gaussian.
    model.set_beam_profile("uniform")
    ratio = spot.rms_radius / model.trace_fast().spot.rms_radius
    assert ratio == pytest.approx(0.5861 / 0.7071, rel=0.005)


def test_best_focus_follows_the_light():
    # A plano-convex singlet focuses its rim short (spherical aberration). Under a Gaussian
    # beam the dim rim counts for less, so the best focus moves out towards the paraxial one.
    model = OpticalModel(empty=True)
    model.insert_element(model.make_lens("LA1131", front_z=100.0))
    model.state.fields[0].diameter_mm = 20.0
    model.autofocus()
    uniform_z = model.state.image_z
    model.set_beam_profile("gaussian")
    model.autofocus()
    paraxial_z = model.state.lenses[0].back_z + model.trace_fast().summary.back_focal_length
    assert uniform_z + 0.05 < model.state.image_z < paraxial_z
    through = model.compute_through_focus(model.trace_fast())
    assert through.best_offset == pytest.approx(0.0, abs=1e-9)
    assert np.argmin(through.rms_current) == np.argmin(np.abs(through.offsets))


@pytest.mark.parametrize(
    ("angle_deg", "percent"), [(-10.0, 88.5), (-5.0, 87.5), (0.0, 86.5), (5.0, 85.2), (10.0, 83.6)]
)
def test_the_power_off_the_mirror_against_scan_angle(angle_deg, percent):
    model = paraxial_model()
    model.set_scan_mirror(True)
    (share,) = mirror_power_shares(model.state, np.array([angle_deg]))
    assert 100.0 * share == pytest.approx(percent, abs=0.05)


def test_the_power_at_rest_is_exact_and_matches_a_count_of_rays():
    model = paraxial_model()
    model.set_scan_mirror(True, thickness_mm=3.0)
    (rest,) = mirror_power_shares(model.state, np.zeros(1))
    assert rest == pytest.approx(1.0 - math.exp(-2.0), abs=1e-12)
    # The integral again, from 20000 rays of equal area over the turned outline.
    angle = 12.0
    x, y = pupil_points(20000)
    weights = ray_weights(model.state, BeamField(angle_deg=angle), x, y)
    area_over_rest = math.sqrt(2.0) * math.sin(math.radians(45.0 - angle / 2.0))
    expected = 2.0 * area_over_rest * weights.mean()
    assert mirror_power_shares(model.state, np.array([angle]))[0] == pytest.approx(expected, 1e-4)


def test_the_power_into_a_back_aperture_is_the_mirrors_times_the_share_inside():
    model = paraxial_model()
    model.insert_element(model.make_aperture(LENS_Z - 20.0, 6.0))
    model.set_back_aperture(0)
    model.set_scan_mirror(True, max_scan_angle_deg=4.0)
    result = compute_back_aperture(model.state, max_angle_deg=4.0, points=3)
    off_mirror, into = power_curves(result)
    assert off_mirror[1] == pytest.approx(100.0 * result.mirror_share)
    assert into[1] == pytest.approx(100.0 * result.mirror_share * result.share_inside)
    model.set_back_aperture(None)  # the mirror's power needs no back aperture
    result = compute_back_aperture(model.state, max_angle_deg=4.0, points=3)
    assert [name for name, *_rest in power_curves(result)] == ["off the mirror"]
    reply = DesignTools(model).get_back_aperture(max_angle_deg=4.0, points=3)
    assert reply["mirror_power"][1] == {"angle_deg": 0.0, "fraction_of_laser": 0.8647}


def test_a_mirrors_rays_are_as_bright_as_the_laser_they_came_off():
    model = paraxial_model()
    model.set_scan_mirror(True)
    x, y = np.array([0.0, 0.0]), np.array([1.0, -1.0])
    light = BeamField(angle_deg=10.0)
    weights = ray_weights(model.state, light, x, y)
    # The ends of the turned mirror reach z = r sqrt(2) sin(40 deg) across the laser.
    reach = math.sqrt(2.0) * math.sin(math.radians(40.0))
    assert weights == pytest.approx([math.exp(-2.0 * reach**2)] * 2)


def test_switching_the_mirror_on_makes_the_beams_gaussian():
    model = act508_model()
    assert model.state.beam_profile == BeamProfile.UNIFORM
    model.set_scan_mirror(True)
    assert model.state.beam_profile == BeamProfile.GAUSSIAN
    model.set_beam_profile("uniform")
    model.set_scan_mirror(max_scan_angle_deg=3.0)  # a change leaves the choice alone
    assert model.state.beam_profile == BeamProfile.UNIFORM
    model.set_scan_mirror(False)
    model.set_scan_mirror(True)
    model.set_scan_mirror(False)
    assert model.state.beam_profile == BeamProfile.GAUSSIAN


def test_the_profile_in_words():
    model = act508_model()
    assert beam_profile_text(model.state) == ""
    model.set_beam_profile("gaussian")
    assert beam_profile_text(model.state) == "Gaussian, 1/e² diameter 1 × the beam's width"


# ------------------------------------------------------------------------------ diffraction


def autocorrelated_limit(frequency: float, pupil_over_edge: float) -> float:
    """The diffraction-limited MTF again, from the pupil's amplitude on a fine grid shifted
    over itself."""
    count = 2001
    line = np.linspace(-1.0, 1.0, count)
    x, y = np.meshgrid(line, line)
    amplitude = np.where(x**2 + y**2 <= 1.0, np.exp(-((pupil_over_edge**2) * (x**2 + y**2))), 0.0)
    shift = int(round(frequency * (count - 1)))
    overlap = np.sum(amplitude[:, shift:] * amplitude[:, : count - shift])
    return float(overlap / np.sum(amplitude**2))


@pytest.mark.parametrize("pupil_over_edge", [1.0, 0.6])
def test_the_diffraction_limit_of_a_gaussian_pupil(pupil_over_edge):
    frequencies = np.array([0.0, 0.2, 0.5, 0.8])
    ours = gaussian_diffraction_limit(frequencies, pupil_over_edge)
    expected = [autocorrelated_limit(value, pupil_over_edge) for value in frequencies]
    assert ours == pytest.approx(expected, abs=2e-3)
    assert gaussian_diffraction_limit(np.array([1.0]), pupil_over_edge) == pytest.approx(0.0)


def test_an_evenly_lit_pupil_is_the_limit_of_a_wide_gaussian():
    ratio = np.linspace(0.0, 1.0, 11)
    even = (2 / np.pi) * (np.arccos(ratio) - ratio * np.sqrt(1 - ratio**2))
    assert gaussian_diffraction_limit(ratio, 1e-4) == pytest.approx(even, abs=1e-6)


def defocused_wave(waves: float, gaussian: bool) -> PupilWave:
    """A circular pupil with ``waves`` of defocus at its rim, lit evenly or by a Gaussian."""
    x, y, row, column = pupil_grid(257)
    radius_squared = x**2 + y**2
    amplitude = np.exp(-radius_squared) if gaussian else np.ones_like(x)
    return PupilWave(
        500.0,
        phase_mm=waves * 500e-6 * radius_squared,
        cosine_l=0.05 * x,
        cosine_m=0.05 * y,
        row=row,
        column=column,
        amplitude=amplitude,
    )


@pytest.mark.parametrize("waves", [0.1, 0.35])
def test_the_strehl_ratio_of_a_defocused_gaussian_pupil(waves):
    # With u the square of the radius the on-axis amplitude is the integral over 0 to 1 of
    # exp(-u) exp(2 pi i a u), over that of exp(-u).
    exponent = 1.0 - 2j * math.pi * waves
    expected = abs((1.0 - np.exp(-exponent)) / exponent / (1.0 - math.exp(-1.0))) ** 2
    centre = np.zeros(1)
    gaussian = defocused_wave(waves, True)
    assert gaussian.intensity(centre, centre)[0, 0] == pytest.approx(expected, rel=2e-3)
    even = defocused_wave(waves, False).intensity(centre, centre)[0, 0]
    assert even == pytest.approx(np.sinc(waves) ** 2, rel=2e-3)


def test_the_wavefront_error_of_a_defocused_gaussian_pupil():
    # The spread of u = radius^2 is 1 / sqrt(12) of an even pupil's rim value. Counted by the
    # amplitude exp(-u) as Zemax does (#244), over [0, 1] it is the spread of u under that weight:
    # the moments of u exp(-u) are 1 - 2/e (first) and 2 - 5/e (second), over 1 - 1/e.
    assert defocused_wave(0.2, False).rms_waves == pytest.approx(0.2 / math.sqrt(12), rel=2e-3)
    total = 1.0 - math.exp(-1.0)
    mean = (1.0 - 2.0 * math.exp(-1.0)) / total
    spread = math.sqrt((2.0 - 5.0 * math.exp(-1.0)) / total - mean**2)
    assert defocused_wave(0.2, True).rms_waves == pytest.approx(0.2 * spread, rel=2e-3)


# Zemax's OPD (waves) on the axis of the evaluation's apodization_gaussian_no_stop (G = 1) and
# apodization_gaussian_overfilled (G = 0.25), as the even polynomial c2 r^2 + c4 r^4 + c6 r^6 +
# c8 r^8 in the pupil radius r that fits its hexapolar rays to 1e-8 waves, with its RMS
# wavefront (centroid) operand: 0.1042 and 0.1378 waves. Weighted by the amplitude exp(-G r^2) the
# 20-ring hexapolar sum gives 0.1050 and 0.1381, by intensity 0.1108 and 0.1419, unweighted
# 0.0980 and 0.1340 (#244).
ZEMAX_GAUSSIAN_AXIS = [
    (1.0, (-1.32262654, 1.19776436, 1.67755756e-2, 2.64667049e-4), 0.1042),
    (0.25, (-1.55069624, 1.19642077, 1.67597452e-2, 2.64443731e-4), 0.1378),
]


def zemax_gaussian_axis_wave(decay: float, coefficients: tuple, apodised: bool = True) -> PupilWave:
    """A pupil lit by exp(-``decay`` r^2) in amplitude, with the OPD of ``coefficients`` waves."""
    x, y, row, column = pupil_grid(257)
    radius_squared = x**2 + y**2
    waves = sum(c * radius_squared ** (n + 1) for n, c in enumerate(coefficients))
    amplitude = np.exp(-decay * radius_squared) if apodised else np.ones_like(x)
    return PupilWave(
        500.0,
        phase_mm=waves * 500e-6,
        cosine_l=0.05 * x,
        cosine_m=0.05 * y,
        row=row,
        column=column,
        pupil_x=x,
        pupil_y=y,
        amplitude=amplitude,
    )


@pytest.mark.parametrize(("decay", "coefficients", "zemax_rms"), ZEMAX_GAUSSIAN_AXIS)
def test_the_rms_wavefront_of_a_gaussian_beam_is_weighted_by_amplitude_as_zemaxs_is(
    decay, coefficients, zemax_rms
):
    """#244: Zemax's RMS wavefront counts each ray by its amplitude (the square root of the
    intensity), in the mean, the tilt fit and the spread: within 1 % of its operand, where
    counting by intensity is 3 to 6 % high and not weighting 3 to 6 % low."""
    wave = zemax_gaussian_axis_wave(decay, coefficients)
    assert wave.rms_waves == pytest.approx(zemax_rms, rel=0.01)

    even = zemax_gaussian_axis_wave(decay, coefficients, apodised=False)
    by_intensity = replace(even, amplitude=wave.amplitude**2).rms_waves
    # Counting each ray by its intensity: the weight is the amplitude squared.
    assert by_intensity > zemax_rms * 1.025
    assert even.rms_waves < zemax_rms * 0.975


def test_the_wavefront_map_and_best_focus_count_the_amplitude_like_the_rms():
    wave = zemax_gaussian_axis_wave(1.0, ZEMAX_GAUSSIAN_AXIS[0][1])
    # No tilt on the axis: the RMS about the mean is the map's, and the same by hand.
    waves = wave.phase_mm / wave.wavelength_mm
    mean = np.average(waves, weights=wave.amplitude)
    by_hand = math.sqrt(np.average((waves - mean) ** 2, weights=wave.amplitude))
    assert wave.rms_waves == pytest.approx(by_hand, rel=1e-9)

    # The defocus that makes the weighted variance smallest is where its derivative is zero.
    offset_mm = wave.best_focus_offset_mm()
    cosine_n = np.sqrt(1.0 - wave.cosine_l**2 - wave.cosine_m**2)

    def variance(shift_mm: float) -> float:
        moved = replace(wave, phase_mm=wave.phase_mm + shift_mm * cosine_n)
        return moved.rms_waves**2

    assert variance(offset_mm) <= variance(offset_mm - 1e-4)
    assert variance(offset_mm) <= variance(offset_mm + 1e-4)


def test_an_evenly_lit_pupil_has_the_same_rms_wavefront_by_any_weighting():
    wave = zemax_gaussian_axis_wave(1.0, ZEMAX_GAUSSIAN_AXIS[0][1], apodised=False)
    waves = wave.phase_mm / wave.wavelength_mm
    assert wave.rms_waves == pytest.approx(float(np.std(waves)), rel=1e-12)


@pytest.mark.parametrize(
    ("angle_deg", "iris_mm", "mirror"),
    [(0.0, None, False), (1.0, None, False), (0.0, 12.0, False), (0.0, None, True)],
)
def test_the_mtf_and_the_colour_mtf_agree_for_gaussian_light(angle_deg, iris_mm, mirror):
    # Both are RayCrafter's own (#174). The iris cuts the beam inside its edge; the profile
    # changes these curves by 0.04 to 0.08, far more than the agreement asked for.
    model = act508_model()
    model.state.fields[0].diameter_mm = 20.0
    model.state.fields[0].angle_deg = angle_deg
    if iris_mm is not None:
        model.insert_element(model.make_aperture(80.0, iris_mm))
    model.autofocus()
    if mirror:
        model.set_scan_mirror(True, max_scan_angle_deg=0.0, angle_count=1)
    model.set_beam_profile("gaussian")
    theirs = model.compute_mtf()
    ours = model.compute_polychromatic_mtf()
    for name in ("frequency", "tangential", "sagittal", "limit_tangential", "limit_sagittal"):
        assert getattr(theirs, name) == pytest.approx(getattr(ours, name), abs=1e-9)
    # The profile is in the limit: a Gaussian beam's dim rim adds less fine detail, so its
    # limit is above an evenly lit pupil's.
    model.set_beam_profile("uniform")
    assert model.compute_mtf().limit_tangential[30] < theirs.limit_tangential[30] - 0.01


def test_a_gaussian_beam_changes_the_psf_and_a_perfect_one_stays_perfect():
    model = paraxial_model()
    assert model.compute_psf().strehl == pytest.approx(1.0, abs=1e-3)
    real = act508_model()
    real.state.fields[0].diameter_mm = 30.0
    real.autofocus()
    uniform = real.compute_psf()
    real.set_beam_profile("gaussian")
    gaussian = real.compute_psf()
    assert gaussian.strehl != pytest.approx(uniform.strehl, abs=1e-3)
    assert gaussian.rms_wavefront_waves != pytest.approx(uniform.rms_wavefront_waves, rel=1e-2)
    assert gaussian.intensity.max() <= 1.0 + 1e-9


def test_a_scene_is_imaged_with_uniform_light():
    model = paraxial_model()
    lit, _notes = scene_lighting(model.state)
    assert lit.beam_profile == BeamProfile.UNIFORM
    assert model.state.beam_profile == BeamProfile.GAUSSIAN


def test_an_unknown_profile_is_refused():
    with pytest.raises(ValueError, match="beam profile"):
        act508_model().set_beam_profile("top hat")


def test_the_profile_is_saved_and_sent_to_other_processes():
    model = paraxial_model()
    assert state_from_dict(state_to_dict(model.state)) == model.state
    assert project_from_dict(project_to_dict(model.state)).beam_profile == BeamProfile.GAUSSIAN
    data = project_to_dict(model.state)
    data["beam_profile"] = "flat"
    with pytest.raises(ProjectFileError, match="beam_profile"):
        project_from_dict(data)


@pytest.mark.parametrize("profile, note", [("uniform", ""), ("gaussian", "uniform pupil")])
def test_with_a_gaussian_beam_the_airy_radius_is_said_to_be_that_of_a_uniform_pupil(profile, note):
    model = act508_model()
    model.set_beam_profile(profile)
    state = model.state
    fast_trace = analysis.trace_fast(state)

    results = [
        focus_curves.compute_through_focus(state, fast_trace),
        wavefront_results.compute_psf(state),
        compute_rms_vs_field(state),
        polychromatic.compute_polychromatic_spot(state),
    ]

    assert [result.airy_note for result in results] == [note] * len(results)
    name = f"Airy radius ({note})" if note else "Airy radius"
    assert name in plot_geometry.psf_text(results[1])
    assert f">{name}<" in html_report.build_report_html(model)  # the report's readout


# ---------------------------------------------------------------------- the fill factor (#141)


def inside_filled(radius_over_edge: float, fill_factor: float) -> float:
    """The share of the light of a beam cut at its edge, whose 1/e^2 radius is ``fill_factor``
    edge radii, inside a circle: (1 - exp(-2 a^2 / w^2)) over that at the edge."""
    w_squared = fill_factor**2
    return (1.0 - math.exp(-2.0 * radius_over_edge**2 / w_squared)) / (
        1.0 - math.exp(-2.0 / w_squared)
    )


@pytest.mark.parametrize("fill_factor", [0.5, 2.0])
def test_a_ray_at_the_edge_is_as_bright_as_the_fill_factor_says(fill_factor):
    model = paraxial_model()
    model.set_gaussian_fill_factor(fill_factor)
    x, y = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, fill_factor / 2.0])
    weights = ray_weights(model.state, model.state.fields[0], x, y)
    # At the 1/e^2 radius (F edge radii) the brightness would be e^-2; half way, e^-0.5.
    assert weights == pytest.approx([1.0, math.exp(-2.0 / fill_factor**2), math.exp(-0.5)])


@pytest.mark.parametrize("fill_factor", [0.5, 2.0])
def test_the_light_inside_an_aperture_follows_the_fill_factor(fill_factor):
    model = paraxial_model()
    model.set_gaussian_fill_factor(fill_factor)
    model.insert_element(model.make_aperture(LENS_Z - 20.0, 6.0))
    model.set_back_aperture(0)
    result = compute_back_aperture(model.state, max_angle_deg=0.5, points=3)
    expected = inside_filled(0.6, fill_factor)
    assert result.field_footprints[0].fraction_inside == pytest.approx(expected, abs=6e-3)


@pytest.mark.parametrize("fill_factor", [0.5, 1.0, 2.0])
def test_a_defocused_spot_has_the_rms_radius_of_its_gaussian_disc(fill_factor):
    model = paraxial_model(defocus_mm=10.0)  # a disc 1 mm across
    model.set_gaussian_fill_factor(fill_factor)
    # The mean of u = r^2 (edge radii) under exp(-a u), a = 2 / F^2, from u = 0 to 1.
    a = 2.0 / fill_factor**2
    mean_square = 1.0 / a - math.exp(-a) / (1.0 - math.exp(-a))
    # The quadrature is exact for polynomials in u; exp(-8 u), at F = 0.5, to about 1e-5.
    assert model.trace_fast().spot.rms_radius == pytest.approx(
        0.5 * math.sqrt(mean_square), rel=1e-4
    )


def test_the_power_off_the_mirror_follows_the_fill_factor():
    model = paraxial_model()
    model.set_scan_mirror(True)
    model.set_gaussian_fill_factor(2.0)
    (rest,) = mirror_power_shares(model.state, np.zeros(1))
    assert rest == pytest.approx(1.0 - math.exp(-0.5), abs=1e-12)
    assert beam_profile_text(model.state) == "Gaussian, 1/e² diameter 2 × the mirror at rest"


@pytest.mark.parametrize("fill_factor", [0.0, 0.05, 11.0, -1.0])
def test_a_fill_factor_out_of_range_is_refused(fill_factor):
    with pytest.raises(ValueError, match="fill factor"):
        act508_model().set_gaussian_fill_factor(fill_factor)


def test_the_fill_factor_is_saved():
    model = paraxial_model()
    model.set_gaussian_fill_factor(1.5)
    assert state_from_dict(state_to_dict(model.state)) == model.state
    assert project_from_dict(project_to_dict(model.state)).gaussian_fill_factor == 1.5
    data = project_to_dict(model.state)
    data["gaussian_fill_factor"] = 20.0
    with pytest.raises(ProjectFileError, match="gaussian_fill_factor"):
        project_from_dict(data)


def test_scripts_and_agents_set_the_fill_factor():

    bench = act508_bench()
    bench.set_beam_profile("gaussian", fill_factor=1.5)
    assert (bench.beam_profile, bench.gaussian_fill_factor) == ("gaussian", 1.5)
    bench.set_beam_profile(fill_factor=2.0)  # the profile stays
    assert (bench.beam_profile, bench.gaussian_fill_factor) == ("gaussian", 2.0)
    reply = DesignTools(act508_model()).set_beam_profile(fill_factor=0.5)
    assert (reply["beam_profile"], reply["gaussian_fill_factor"]) == ("uniform", 0.5)


def test_a_mean_square_just_below_zero_is_rounding():
    """Rays with negative weights (vanes taken off, #414) can leave the weighted mean square of
    a point spot just below zero (#423): its RMS is then 0, not NaN. Further below, no RMS is
    known: NaN, never an error."""
    assert root_of_mean_square(4.0) == 2.0
    assert root_of_mean_square(-1e-28) == 0.0
    assert np.array_equal(root_of_mean_square(np.array([9.0, -1e-30])), [3.0, 0.0])
    assert math.isnan(root_of_mean_square(float("nan")))
    assert math.isnan(root_of_mean_square(-1e-12))
