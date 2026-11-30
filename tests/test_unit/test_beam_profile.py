"""The beam profile (#133), against integrals of a Gaussian worked out by hand."""

import math

import numpy as np
import pytest

from raycrafter.core import OpticalModel
from raycrafter.core.beam_profile import (
    DIFFRACTION_NOTE,
    mirror_power_shares,
    ray_weights,
)
from raycrafter.core.detector import pupil_points
from raycrafter.core.field_sweep import compute_back_aperture
from raycrafter.core.image_simulation import _lighting
from raycrafter.core.plot_geometry import beam_profile_text, power_curves
from raycrafter.core.project_file import ProjectFileError, project_from_dict, project_to_dict
from raycrafter.core.state import (
    BeamField,
    BeamProfile,
    ObjectPoint,
    state_from_dict,
    state_to_dict,
)
from raycrafter.mcp_server.tools import DesignTools

LENS_Z = 200.0


def inside(radius_over_edge: float) -> float:
    """The share of a beam's light (cut off at its 1/e^2 radius) inside a circle: the issue's
    1 - exp(-2 a^2 / w^2), over that of the whole cut beam."""
    return (1.0 - math.exp(-2.0 * radius_over_edge**2)) / (1.0 - math.exp(-2.0))


def paraxial_model(beam_mm: float = 10.0, defocus_mm: float = 0.0) -> OpticalModel:
    """A Gaussian beam into an ideal 100 mm lens, the image plane near its focus."""
    model = OpticalModel(add_default_lens=False)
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
    weight = np.exp(-2.0 * radius**2)
    assert spot.rms_radius == pytest.approx(0.5 * math.sqrt(np.average(radius**2, weights=weight)))
    # A disc's RMS radius is 0.707 of its radius when even, 0.586 under this Gaussian; the
    # spot's rings of rays count the rim a little too heavily in both.
    model.set_beam_profile("uniform")
    ratio = spot.rms_radius / model.trace_fast().spot.rms_radius
    assert ratio == pytest.approx(0.5861 / 0.7071, rel=0.05)


def test_best_focus_follows_the_light():
    # A plano-convex singlet focuses its rim short (spherical aberration). Under a Gaussian
    # beam the dim rim counts for less, so the best focus moves out towards the paraxial one.
    model = OpticalModel(add_default_lens=False)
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
    model = OpticalModel()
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


def test_diffraction_results_say_they_do_not_use_the_profile():
    model = OpticalModel()
    model.autofocus()
    assert model.compute_mtf().notes == [] and DIFFRACTION_NOTE not in model.compute_psf().notes
    model.set_beam_profile("gaussian")
    for result in (
        model.compute_mtf(),
        model.compute_psf(),
        model.compute_wavefront_vs_field(),
        model.compute_polychromatic_mtf(),
    ):
        assert DIFFRACTION_NOTE in result.notes
    assert beam_profile_text(model.state) == "Gaussian, the beam's edge at 2 SD"


def test_a_scene_is_imaged_with_uniform_light():
    model = paraxial_model()
    lit, _notes = _lighting(model.state)
    assert lit.beam_profile == BeamProfile.UNIFORM
    assert model.state.beam_profile == BeamProfile.GAUSSIAN


def test_an_unknown_profile_is_refused():
    with pytest.raises(ValueError, match="beam profile"):
        OpticalModel().set_beam_profile("top hat")


def test_the_profile_is_saved_and_sent_to_other_processes():
    model = paraxial_model()
    assert state_from_dict(state_to_dict(model.state)) == model.state
    assert project_from_dict(project_to_dict(model.state)).beam_profile == BeamProfile.GAUSSIAN
    data = project_to_dict(model.state)
    data["format_version"] = 10
    del data["beam_profile"]
    assert project_from_dict(data).beam_profile == BeamProfile.UNIFORM
    data = project_to_dict(model.state)
    data["beam_profile"] = "flat"
    with pytest.raises(ProjectFileError, match="beam_profile"):
        project_from_dict(data)
