"""The light leaving the objective, on a plane behind it (2p_tissue_phantom #19, Fig. 5b), on the
hand-worked 4f relay of ``test_collection``."""

import math

import numpy as np
import pytest

from raycrafter.core import scattered_collection, scattered_rays_at
from raycrafter.core.scattered_collection import compute_scattered_collection
from raycrafter.core.scattered_rays_at import (
    aperture_theta_f_deg,
    plane_positions,
    plane_statistics,
)
from raycrafter.core.scattered_rays_at import (
    scattered_rays_at as rays_at,
)
from raycrafter.core.state import PlacedAperture
from raycrafter.core.tissue_scattering import ZINTER_2011_LS100, Emitter
from tests.test_unit.test_collection import BACK_APERTURE_RADIUS_MM, FOCAL_LENGTH_MM, relay
from tests.test_unit.test_scattered_collection import IN_AIR, POINT

OBA_Z_MM = 2 * FOCAL_LENGTH_MM  # the relay's back aperture
TUBE_LENS_Z_MM = 3 * FOCAL_LENGTH_MM


@pytest.fixture(autouse=True)
def nothing_kept():
    scattered_collection._kept.clear()


def share_in_cone(half_angle_rad: float) -> float:
    """The share of the light of an isotropic point inside a cone about the axis."""
    return 0.5 * (1.0 - math.cos(half_angle_rad))


def test_theta_f_reproduces_the_papers_angles():
    """Fig. 5b's axis: D = 23 and 38 mm at 58.45 mm from an OBA of radius 8.55 mm."""
    angles = aperture_theta_f_deg([23.0, 38.0], back_aperture_radius_mm=8.55, distance_mm=58.45)
    assert angles == pytest.approx([2.89, 10.14], abs=0.005)
    # tan theta_f = (D/2 - r) / distance; a circle inside the OBA's has a negative angle
    assert aperture_theta_f_deg([17.1], 8.55, 58.45) == pytest.approx([0.0])
    assert aperture_theta_f_deg([10.0], 8.55, 58.45)[0] < 0.0
    assert np.isnan(aperture_theta_f_deg([23.0], 8.55, 0.0)).all()


def test_a_cone_gives_its_analytic_radial_cumulative():
    """Rays of an isotropic point, stratified in cos(theta) over a cone of half-angle alpha,
    cross a plane 100 mm on: the share inside radius R is (1 - cos atan(R/100)) / (1 - cos
    alpha)."""
    half_angle, distance, count = math.radians(12.0), 100.0, 40_000
    cosine = 1.0 - (1.0 - math.cos(half_angle)) * (np.arange(count) + 0.5) / count
    azimuth = np.arange(count) * 2.399963  # the golden angle: any spread will do
    sine = np.sqrt(1.0 - cosine**2)
    rays = {
        "x": np.zeros(count),
        "y": np.zeros(count),
        "z": np.zeros(count),
        "L": sine * np.cos(azimuth),
        "M": sine * np.sin(azimuth),
        "N": cosine,
    }
    radius, angle = plane_positions(rays, distance)
    assert radius == pytest.approx(distance * sine / cosine)
    assert angle.max() <= 12.0
    # four interleaved "replicates", each as good a sample of the cone
    replicates = [slice(index, None, 4) for index in range(4)]
    diameters = [10.0, 20.0, 40.0, 60.0]
    apertures, angles, radii = plane_statistics(
        [radius[each] for each in replicates], [angle[each] for each in replicates], diameters
    )
    for aperture in apertures:
        expected = (1.0 - math.cos(math.atan(aperture.diameter_mm / 2 / distance))) / (
            1.0 - math.cos(half_angle)
        )
        # the largest, 2 * 100 * tan(12 deg) = 42.5 mm, takes in the whole cone
        assert aperture.fraction_of_oba == pytest.approx(min(expected, 1.0), abs=2e-4)
        assert aperture.standard_error < 1e-3
    assert apertures[-1].fraction_of_oba == 1.0
    # the histograms hold all the rays, and reach the cone's angle and radius
    assert angles.fraction_of_oba.sum() == pytest.approx(1.0)
    assert angles.edges[-1] == 90.0 and angles.fraction_of_oba[12:].sum() == 0.0  # 1 degree bins
    assert radii.fraction_of_oba.sum() == pytest.approx(1.0)  # 0 to 30, the largest aperture's
    assert radii.centres[radii.fraction_of_oba > 0][-1] < distance * math.tan(half_angle)


def test_a_collimated_beam_from_the_relay_gives_the_fraction_for_each_diameter():
    """A point on the front focal plane's axis, isotropic, ideal objective: the beam leaving it
    is collimated, a ray of angle theta at the radius f tan(theta) on any plane. The share
    inside a circle of diameter D is (1 - cos atan(D / 2f)) / (1 - cos theta_max), up to the
    back aperture (Ø20), and all of it beyond."""
    plane_mm = OBA_Z_MM + 58.45
    diameters = [2.0, 6.0, 10.0, 14.0, 20.5, 30.0]
    result = rays_at(
        relay(),
        IN_AIR,
        POINT,
        0.0,
        z_mm=plane_mm,
        aperture_diameters_mm=diameters,
        photons=400_000,
    )
    theta_max = math.atan(BACK_APERTURE_RADIUS_MM / FOCAL_LENGTH_MM)
    for aperture in result.apertures:
        radius = min(0.5 * aperture.diameter_mm, BACK_APERTURE_RADIUS_MM)
        expected = (1.0 - math.cos(math.atan(radius / FOCAL_LENGTH_MM))) / (
            1.0 - math.cos(theta_max)
        )
        assert abs(aperture.fraction_of_oba - expected) < 4 * aperture.standard_error + 1e-3
    assert result.apertures[-1].fraction_of_oba == 1.0
    # theta_f from the back aperture's radius (Ø20) and the distance to the plane
    assert result.oba_radius_mm == BACK_APERTURE_RADIUS_MM
    assert result.distance_mm == pytest.approx(58.45)
    expected_angle = math.degrees(math.atan((15.0 - BACK_APERTURE_RADIUS_MM) / 58.45))
    assert result.apertures[-1].theta_f_deg == pytest.approx(expected_angle)
    # collimated: every ray along the axis, and none farther from it than the back aperture
    assert result.angle_histogram.fraction_of_oba.sum() == pytest.approx(1.0)
    inside_oba = result.radius_histogram.centres < BACK_APERTURE_RADIUS_MM
    assert result.radius_histogram.fraction_of_oba[inside_oba].sum() == pytest.approx(1.0)
    assert result.angle_histogram.fraction_of_oba[0] == pytest.approx(1.0)  # the 0 to 1 degree bin
    assert result.rays_at_oba == pytest.approx(
        0.5 * (1 - math.cos(theta_max)) * result.photons, rel=0.01
    )


def test_an_override_replaces_the_back_apertures_radius_for_theta_f():
    result = rays_at(
        relay(),
        IN_AIR,
        POINT,
        0.0,
        z_mm=OBA_Z_MM + 58.45,
        aperture_diameters_mm=[23.0, 38.0],
        photons=4096,
        oba_radius_mm_override=8.55,
    )
    assert [each.theta_f_deg for each in result.apertures] == pytest.approx(
        [2.89, 10.14], abs=0.005
    )


def test_the_plane_is_a_z_or_the_front_of_an_element_by_index_or_name():
    state = relay(PlacedAperture(z=OBA_Z_MM + 40.0, diameter_mm=18.0))
    common = dict(aperture_diameters_mm=[20.0], photons=4096)
    by_z = rays_at(state, IN_AIR, POINT, 0.0, z_mm=OBA_Z_MM + 40.0, **common)
    by_index = rays_at(state, IN_AIR, POINT, 0.0, element=2, **common)
    by_name = rays_at(state, IN_AIR, POINT, 0.0, element="Aperture Ø18 mm", **common)
    assert by_z.apertures == by_index.apertures == by_name.apertures
    assert by_index.plane == "front of Aperture Ø18 mm (element 2)"
    assert by_index.distance_mm == pytest.approx(40.0)
    assert not any("Not traced" in note for note in by_index.notes)
    ambiguous = "Paraxial f=+50 mm"  # the objective's and the tube lens's name
    with pytest.raises(ValueError, match="2 elements are named"):
        rays_at(state, IN_AIR, POINT, 0.0, element=ambiguous, **common)


def test_an_element_between_the_oba_and_the_plane_is_named_not_traced():
    result = rays_at(
        relay(),
        IN_AIR,
        POINT,
        0.0,
        z_mm=TUBE_LENS_Z_MM + 10.0,
        aperture_diameters_mm=[5.0],
        photons=4096,
    )
    assert any("Paraxial f=+50 mm between the OBA" in note for note in result.notes)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({}, "Give the plane once"),
        ({"z_mm": 120.0, "element": 2}, "Give the plane once"),
        ({"z_mm": OBA_Z_MM - 5.0}, "in front of the objective's back aperture"),
        ({"element": 0}, "in front of the objective's back aperture"),
        ({"element": "No such lens"}, "no element named"),
        ({"element": 9}, "There is no element 9"),
    ],
)
def test_a_plane_in_front_of_the_oba_or_not_given_once_is_refused(kwargs, message):
    with pytest.raises((ValueError, IndexError), match=message):
        rays_at(relay(), IN_AIR, POINT, 0.0, aperture_diameters_mm=[5.0], photons=4096, **kwargs)


def test_with_scattering_the_curve_rises_to_one_and_the_planes_reuse_the_photons(monkeypatch):
    """A sweep over planes and apertures at one depth runs Stage A once per replicate."""
    runs = []
    run_stage_a = scattered_collection.escaping_photons
    monkeypatch.setattr(
        scattered_collection,
        "escaping_photons",
        lambda *args, **kwargs: runs.append(1) or run_stage_a(*args, **kwargs),
    )
    emitter, diameters = Emitter("box", depth_um=300.0), [4.0, 8.0, 12.0, 16.0, 20.0, 25.0]
    near = rays_at(
        relay(),
        ZINTER_2011_LS100,
        emitter,
        300.0,
        z_mm=OBA_Z_MM + 20.0,
        aperture_diameters_mm=diameters,
        photons=20_000,
    )
    far = rays_at(
        relay(),
        ZINTER_2011_LS100,
        emitter,
        300.0,
        z_mm=OBA_Z_MM + 80.0,
        aperture_diameters_mm=diameters,
        photons=20_000,
    )
    assert len(runs) == 4
    for result in (near, far):
        fractions = [each.fraction_of_oba for each in result.apertures]
        assert fractions == sorted(fractions)
        assert 0.0 < fractions[0] < fractions[-1] <= 1.0
        assert all(each.standard_error > 0 for each in result.apertures[:-1])
    # scattered rays leave the axis at an angle: the farther plane has them spread wider
    assert [each.fraction_of_oba for each in far.apertures][0] < [
        each.fraction_of_oba for each in near.apertures
    ][0]
    assert far.angle_histogram.fraction_of_oba.sum() == pytest.approx(1.0)
    assert far.rays_at_oba == near.rays_at_oba > 0
    assert scattered_rays_at.HISTOGRAM_BINS == len(far.radius_histogram.fraction_of_oba)


def test_a_design_with_no_phantom_answer_says_why():
    state = relay()
    state.lenses.clear()
    state.elements.clear()
    result = rays_at(state, IN_AIR, POINT, 0.0, z_mm=100.0, aperture_diameters_mm=[5.0])
    assert result.unavailable_reason and not result.apertures


def test_a_defocused_point_tests_the_distance_to_the_plane():
    """A point 5 mm behind the front focal plane is imaged at z = 600 by the ideal objective
    (55 mm object distance, f = 50): a ray at height h on the objective is at h (600 - z) / 550
    at z. So a circle of radius R on the plane z = 158.45 takes the rays of cone angle up to
    atan(h / 55) with h = 550 R / (600 - z), out of those up to the Ø20 back aperture's
    (h = 11). A wrong distance, or a z offset between frames, changes this."""
    plane_mm, image_mm, theta_max = OBA_Z_MM + 58.45, 600.0, math.atan(11.0 / 55.0)
    diameters = [2.0, 5.0, 8.0, 11.0]
    result = rays_at(
        relay(),
        IN_AIR,
        POINT,
        5000.0,
        z_mm=plane_mm,
        aperture_diameters_mm=diameters,
        photons=400_000,
    )
    for aperture in result.apertures:
        height = 550.0 * 0.5 * aperture.diameter_mm / (image_mm - plane_mm)
        expected = (1.0 - math.cos(math.atan(height / 55.0))) / (1.0 - math.cos(theta_max))
        assert abs(aperture.fraction_of_oba - expected) < 4 * aperture.standard_error + 1e-3
    assert 0.005 < result.apertures[0].fraction_of_oba < result.apertures[-1].fraction_of_oba < 1.0


def test_a_circle_here_gives_the_fraction_an_aperture_there_does():
    """The same photons met by a real Ø8 or Ø14 aperture at z = 140 (``compute_scattered_
    collection``) and by a circle of that diameter on that plane here: equal shares of the
    light leaving the objective."""
    emitter, phantom = Emitter("box", depth_um=300.0), ZINTER_2011_LS100
    plane = rays_at(
        relay(),
        phantom,
        emitter,
        300.0,
        z_mm=140.0,
        aperture_diameters_mm=[8.0, 14.0],
        photons=40_000,
    )
    for aperture in plane.apertures:
        diameter = int(aperture.diameter_mm)
        state = relay(PlacedAperture(z=140.0, diameter_mm=aperture.diameter_mm))
        collected = compute_scattered_collection(state, phantom, emitter, photons=40_000)
        there = collected.depths[0].place(f"Aperture Ø{diameter} mm (element 2)")
        assert aperture.fraction_of_oba == pytest.approx(there.fraction_of_oba, abs=1e-12)
        assert aperture.standard_error == pytest.approx(there.standard_error_of_oba, abs=1e-12)
        assert 0.05 < aperture.fraction_of_oba < 0.95


def test_the_histograms_have_the_same_bins_whatever_the_depth_and_can_be_given():
    common = dict(z_mm=OBA_Z_MM + 40.0, aperture_diameters_mm=[10.0, 30.0], photons=20_000)
    shallow = rays_at(relay(), ZINTER_2011_LS100, Emitter("box"), 100.0, **common)
    deep = rays_at(relay(), ZINTER_2011_LS100, Emitter("box"), 400.0, **common)
    for name in ("angle_histogram", "radius_histogram"):
        assert np.array_equal(getattr(shallow, name).edges, getattr(deep, name).edges)
    assert shallow.radius_histogram.edges[-1] == 15.0  # the largest aperture's radius
    assert shallow.angle_histogram.edges[-1] == 90.0
    given = rays_at(
        relay(),
        ZINTER_2011_LS100,
        Emitter("box"),
        100.0,
        angle_edges_deg=[0.0, 1.0, 5.0, 90.0],
        radius_edges_mm=[0.0, 5.0, 10.0],
        **common,
    )
    assert list(given.angle_histogram.edges) == [0.0, 1.0, 5.0, 90.0]
    assert given.radius_histogram.fraction_of_oba.shape == (2,)


def test_a_ray_going_backwards_reaches_no_plane_and_is_in_no_histogram():
    rays = {name: np.array([0.0, 0.0]) for name in "xyzLM"}
    rays["N"] = np.array([1.0, -1.0])
    radius, angle = plane_positions(rays, 10.0)
    assert np.isnan(radius[1]) and np.isnan(angle[1]) and radius[0] == 0.0 and angle[0] == 0.0
    apertures, angles, radii = plane_statistics([radius], [angle], [4.0])
    assert apertures[0].fraction_of_oba == 0.5  # outside every circle, but in the total
    assert angles.fraction_of_oba.sum() == radii.fraction_of_oba.sum() == 0.5


def test_a_replicate_with_no_rays_makes_the_results_nan_and_a_note_says_which():
    both = [np.array([0.0, 1.0]), np.array([])]
    apertures, angles, radii = plane_statistics(both, both, [4.0])
    assert math.isnan(apertures[0].fraction_of_oba)
    assert np.isnan(angles.fraction_of_oba).all() and np.isnan(radii.fraction_of_oba).all()
    result = rays_at(
        relay(),
        IN_AIR,
        POINT,
        0.0,
        z_mm=OBA_Z_MM + 5.0,
        aperture_diameters_mm=[4.0],
        photons=4,
        replicates=4,
    )
    assert result.rays_at_oba < 4  # the cone takes in about 2% of the light
    assert any("No ray leaves the objective in replicate" in note for note in result.notes)
    assert math.isnan(result.apertures[0].fraction_of_oba)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"aperture_diameters_mm": [-5.0]}, "positive numbers"),
        ({"aperture_diameters_mm": [math.nan]}, "positive numbers"),
        ({"aperture_diameters_mm": [0.0]}, "positive numbers"),
        ({"photons": 0}, "at least 1"),
        ({"replicates": 0}, "at least 1"),
        ({"angle_edges_deg": [0.0]}, "angle_edges_deg must be"),
        ({"radius_edges_mm": [0.0, 5.0, 5.0]}, "radius_edges_mm must be"),
    ],
)
def test_nonsense_inputs_are_refused_with_a_reason(kwargs, message):
    arguments = dict(z_mm=120.0, aperture_diameters_mm=[5.0], photons=4096) | kwargs
    with pytest.raises(ValueError, match=message):
        rays_at(relay(), IN_AIR, POINT, 0.0, **arguments)


def test_a_lens_as_the_oba_notes_that_its_clear_radius_is_not_its_pupil():
    state = relay()
    state.elements[1] = state.elements[2]  # the tube lens, a lens, as the back aperture
    state.elements[1].is_back_aperture = True
    result = rays_at(
        state, IN_AIR, POINT, 0.0, z_mm=210.0, aperture_diameters_mm=[5.0], photons=4096
    )
    assert any("not its pupil's radius" in note for note in result.notes)
    given = rays_at(
        state,
        IN_AIR,
        POINT,
        0.0,
        z_mm=210.0,
        aperture_diameters_mm=[5.0],
        photons=4096,
        oba_radius_mm_override=8.55,
    )
    assert not any("not its pupil's radius" in note for note in given.notes)
