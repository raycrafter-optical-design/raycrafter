"""What a glass face reflects at an angle (#540), against Fresnel's equations, an independent
thin-film calculation, the conservation of energy, and curves makers publish at an angle."""

import math

import numpy as np
import pytest

from raycrafter.core import face_reflection
from raycrafter.core.face_reflection import (
    ASSUMED,
    BROADBAND,
    FILM,
    FRESNEL,
    HELD,
    LEAST,
    MOST,
    Face,
    face_reflectance,
    fresnel_reflectance_at,
    incidence_cosines,
    polarised_fresnel_at,
    reference_rise,
    stack_reflectance_at,
)
from raycrafter.core.lens_coating import thin_film_reflectance

ANGLES_DEG = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 75.0, 85.0])
COSINES = np.cos(np.radians(ANGLES_DEG))

# Thorlabs' broadband coatings measured at several angles of incidence: the reflectance of one
# face in percent, averaged here over the coating's band, at 0, 30 and 45 degrees. From the data
# files of the N-BK7 windows page (thorlabs.com/images/TabImages/C7_AR-Coating.xlsx and so on,
# read 2026-12-26; 1 nm steps). The polarisation is not stated: taken as unpolarised.
PUBLISHED = {
    "C6": ((350.0, 450.0), (0.065, 0.172, 0.780)),
    "C7": ((400.0, 700.0), (0.262, 0.466, 1.229)),
    "C11": ((610.0, 860.0), (0.069, 0.211, 0.913)),
    "C13": ((700.0, 1100.0), (0.078, 0.197, 0.828)),
}


def interface(index_before, cos_before, index_after, cos_after, is_p):
    """Fresnel's amplitude coefficients (reflected, transmitted) of one interface, written out
    separately from the module under test."""
    if is_p:
        down = index_after * cos_before + index_before * cos_after
        return (
            (index_after * cos_before - index_before * cos_after) / down,
            2.0 * index_before * cos_before / down,
        )
    down = index_before * cos_before + index_after * cos_after
    return (
        (index_before * cos_before - index_after * cos_after) / down,
        2.0 * index_before * cos_before / down,
    )


def airy_stack(index_before, layers, index_after, wavelength_nm, cos_before, is_p):
    """The shares reflected and transmitted by thin layers, by summing the beams reflected back
    and forth in each layer (Airy's formula), from the glass outwards: a different route from
    the characteristic matrices of the module. ``layers`` is (index, thickness in nm), in the
    order the light meets them."""
    indices = [index_before, *[index for index, _ in layers], index_after]
    sine = index_before * math.sqrt(1.0 - cos_before**2)
    cosines = [np.sqrt(1.0 - (sine / index) ** 2 + 0.0j) for index in indices]
    # The last interface, then each layer in front of it in turn
    reflected, passed = interface(indices[-2], cosines[-2], indices[-1], cosines[-1], is_p)
    for position in range(len(layers) - 1, -1, -1):
        index, thickness_nm = layers[position]
        phase = 2.0 * math.pi * index * thickness_nm * cosines[position + 1] / wavelength_nm
        front_r, front_t = interface(
            indices[position], cosines[position], index, cosines[position + 1], is_p
        )
        round_trip = np.exp(2.0j * phase)
        down = 1.0 + front_r * reflected * round_trip
        reflected, passed = (
            (front_r + reflected * round_trip) / down,
            front_t * passed * np.exp(1.0j * phase) / down,
        )
    # The power through a face goes with the index times the cosine on each side
    power = (index_after * cosines[-1]).real / (index_before * cos_before)
    return abs(reflected) ** 2, power * abs(passed) ** 2


def test_at_normal_incidence_a_bare_face_reflects_the_textbook_share():
    assert fresnel_reflectance_at(1.0, 1.5, np.ones(1))[0] == pytest.approx(0.04)
    assert fresnel_reflectance_at(1.5, 1.0, np.ones(1))[0] == pytest.approx(0.04)


def test_at_45_degrees_p_reflects_the_square_of_what_s_does():
    # An identity of Fresnel's equations at 45 degrees, for any pair of indices
    s, p = polarised_fresnel_at(1.0, 1.5, np.array([math.cos(math.radians(45.0))]))
    assert s[0] == pytest.approx(0.0920, abs=1e-4)
    assert p[0] == pytest.approx(s[0] ** 2, rel=1e-12)


def test_p_polarised_light_is_not_reflected_at_brewsters_angle():
    brewster = math.atan(1.52)
    s, p = polarised_fresnel_at(1.0, 1.52, np.array([math.cos(brewster)]))
    assert p[0] == pytest.approx(0.0, abs=1e-15)
    assert s[0] > 0.1


def test_beyond_the_critical_angle_all_the_light_is_reflected():
    critical = math.asin(1.0 / 1.5)
    cosines = np.cos(np.array([critical - 0.01, critical + 0.01, 1.5]))
    reflected = fresnel_reflectance_at(1.5, 1.0, cosines)
    assert reflected[0] < 1.0
    assert reflected[1] == 1.0 and reflected[2] == 1.0


def test_a_bare_face_reflects_the_same_from_either_side_along_the_same_ray():
    inside = np.sqrt(1.0 - (np.sqrt(1.0 - COSINES**2) / 1.52) ** 2)
    assert fresnel_reflectance_at(1.52, 1.0, inside) == pytest.approx(
        fresnel_reflectance_at(1.0, 1.52, COSINES), rel=1e-10
    )


def test_no_layers_is_fresnel():
    s, p = stack_reflectance_at(1.0, (), (), 1.52, 550.0, COSINES)
    expected_s, expected_p = polarised_fresnel_at(1.0, 1.52, COSINES)
    assert s == pytest.approx(expected_s, rel=1e-9)
    assert p == pytest.approx(expected_p, rel=1e-9, abs=1e-15)


def test_one_layer_at_normal_incidence_is_the_formula_of_the_lens_coating():
    wavelengths = np.array([400.0, 550.0, 700.0])
    s, p = stack_reflectance_at(1.0, (1.38,), (99.6,), 1.52, wavelengths, np.ones(1))
    expected = thin_film_reflectance(1.0, 1.38, 1.52, wavelengths, 99.6)
    assert s == pytest.approx(expected, rel=1e-10)
    assert p == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize(
    "layers",
    [
        [(1.38, 99.6)],
        [(1.38, 99.6), (2.05, 134.1), (1.63, 84.4)],
        [(1.46, 30.0), (2.3, 180.0), (1.46, 55.0), (2.3, 12.0)],
    ],
)
@pytest.mark.parametrize("wavelength_nm", [450.0, 550.0, 700.0])
def test_layers_at_an_angle_agree_with_summed_beams_and_conserve_the_light(layers, wavelength_nm):
    indices = tuple(index for index, _ in layers)
    thicknesses = tuple(thickness for _, thickness in layers)
    s, p = stack_reflectance_at(1.0, indices, thicknesses, 1.52, wavelength_nm, COSINES)
    for position, cosine in enumerate(COSINES):
        for ours, is_p in ((s, False), (p, True)):
            reflected, passed = airy_stack(1.0, layers, 1.52, wavelength_nm, cosine, is_p)
            assert ours[position] == pytest.approx(reflected, rel=1e-9, abs=1e-13)
            # Layers that do not absorb: reflected + transmitted = all
            assert ours[position] + passed == pytest.approx(1.0, abs=1e-12)


def test_layers_reflect_the_same_from_the_glass_side_along_the_same_ray():
    layers, thicknesses = (1.38, 2.05, 1.63), (99.6, 134.1, 84.4)
    in_glass = np.sqrt(1.0 - (np.sqrt(1.0 - COSINES**2) / 1.52) ** 2)
    from_air = stack_reflectance_at(1.0, layers, thicknesses, 1.52, 550.0, COSINES)
    from_glass = stack_reflectance_at(1.52, layers[::-1], thicknesses[::-1], 1.0, 550.0, in_glass)
    assert from_glass[0] == pytest.approx(from_air[0], rel=1e-8)
    assert from_glass[1] == pytest.approx(from_air[1], rel=1e-8, abs=1e-13)


def test_the_angle_of_incidence_is_found_from_the_two_directions_of_a_ray():
    generator = np.random.default_rng(540)
    normals = generator.normal(size=(3, 200))
    normals /= np.linalg.norm(normals, axis=0)
    before = generator.normal(size=(3, 200))
    before /= np.linalg.norm(before, axis=0)
    normals *= np.sign(np.sum(normals * before, axis=0))  # along the light
    index_before, index_after = 1.0, 1.7
    cos_before = np.sum(normals * before, axis=0)
    # Snell's law with the real normals
    ratio = index_before / index_after
    cos_after = np.sqrt(1.0 - ratio**2 * (1.0 - cos_before**2))
    after = ratio * before + (cos_after - ratio * cos_before) * normals
    found = incidence_cosines(index_before, index_after, before, after)
    assert found[0] == pytest.approx(cos_before, abs=1e-12)
    assert found[1] == pytest.approx(cos_after, abs=1e-12)


def test_a_ray_with_no_direction_has_no_angle_and_an_unbent_one_is_head_on():
    stopped = np.full((3, 1), np.nan)
    assert np.isnan(incidence_cosines(1.0, 1.5, stopped, stopped)[0][0])
    along = np.array([[0.6], [0.0], [0.8]])
    assert incidence_cosines(1.33, 1.33, along, along)[0][0] == 1.0


def face(model: str, reflectance: float, **more) -> Face:
    return Face(3, 1, 1.0, 1.52, 550.0, reflectance, model, **more)


@pytest.mark.parametrize(
    "one",
    [
        face(FRESNEL, float(fresnel_reflectance_at(1.0, 1.52, np.ones(1))[0])),
        face(FILM, 0.0175, film_index=1.38, film_thickness_nm=99.6),
        face(HELD, 0.02),
        face(BROADBAND, 0.005, band_nm=(350.0, 700.0)),
    ],
)
def test_at_normal_incidence_every_model_gives_what_transmission_has(one):
    reflected = face_reflectance(one, np.ones(1), np.ones(1))
    assert reflected[:, 0] == pytest.approx(one.normal_reflectance, rel=1e-12)


def test_what_is_known_exactly_has_no_range():
    in_glass = np.sqrt(1.0 - (np.sqrt(1.0 - COSINES**2) / 1.52) ** 2)
    for one in (
        face(FRESNEL, 0.0426),
        face(FILM, 0.013, film_index=1.38, film_thickness_nm=99.6),
        face(HELD, 0.02),
    ):
        reflected = face_reflectance(one, COSINES, in_glass)
        assert np.array_equal(reflected[LEAST], reflected[ASSUMED])
        assert np.array_equal(reflected[MOST], reflected[ASSUMED])
    held = face_reflectance(face(HELD, 0.02), COSINES, in_glass)
    assert np.all(held == 0.02)


def test_a_broadband_coating_rises_with_angle_between_its_least_and_most_and_below_bare_glass():
    one = face(BROADBAND, 0.005, band_nm=(350.0, 700.0))
    in_glass = np.sqrt(1.0 - (np.sqrt(1.0 - COSINES**2) / 1.52) ** 2)
    reflected = face_reflectance(one, COSINES, in_glass)
    bare = fresnel_reflectance_at(1.0, 1.52, COSINES)
    steep = ANGLES_DEG >= 40.0
    assert np.all(reflected[LEAST][steep] < reflected[ASSUMED][steep])
    assert np.all(reflected[ASSUMED][steep] <= reflected[MOST][steep])
    assert np.all(reflected <= np.maximum(bare, 0.005) + 1e-15)
    assert np.all(np.diff(reflected[ASSUMED]) >= 0.0)
    # Met from inside the glass, along the same rays, it is the same coating
    from_glass = face_reflectance(
        Face(3, 1, 1.52, 1.0, 550.0, 0.005, BROADBAND, band_nm=(350.0, 700.0)), in_glass, COSINES
    )
    assert from_glass == pytest.approx(reflected, rel=1e-9)


@pytest.mark.parametrize("name", sorted(PUBLISHED))
def test_the_assumed_rise_agrees_with_what_thorlabs_publishes_at_an_angle(name):
    band_nm, (at_0, at_30, at_45) = PUBLISHED[name]
    one = face(BROADBAND, at_0 / 100.0, band_nm=band_nm)
    cosines = np.cos(np.radians([30.0, 45.0]))
    in_glass = np.sqrt(1.0 - (1.0 - cosines**2) / 1.52**2)
    assumed, least, most = 100.0 * face_reflectance(one, cosines, in_glass)
    # At 45 degrees within a quarter of a point, and inside the range given
    assert assumed[1] == pytest.approx(at_45, abs=0.25)
    assert least[1] < at_45 < most[1]
    # The range is the published value plus half and twice the assumed rise
    assert least[1] - at_0 == pytest.approx(0.5 * (assumed[1] - at_0))
    assert most[1] - at_0 == pytest.approx(2.0 * (assumed[1] - at_0))
    # At 30 degrees, where little has changed yet, within 0.15 points
    assert assumed[0] == pytest.approx(at_30, abs=0.15)


def test_the_scale_of_the_rise_is_the_mean_of_the_published_ratios_at_45_degrees():
    cosine = np.array([math.cos(math.radians(45.0))])
    ratios = [
        (at_45 - at_0) / (100.0 * reference_rise(band_nm, cosine)[0] / face_reflection.RISE_SCALE)
        for band_nm, (at_0, _at_30, at_45) in PUBLISHED.values()
    ]
    assert np.mean(ratios) == pytest.approx(face_reflection.RISE_SCALE, abs=0.05)


# Coatings optimised for the least average reflectance head-on over 350 to 700 nm, on crown glass
# of 1.52 (the review of #540): the layers from the air on, index and thickness (nm)
COATING_DESIGNS = [
    [(1.38, 85.9), (2.05, 115.1), (1.63, 70.9)],
    [(1.38, 105.0), (2.15, 21.5), (1.46, 45.7), (2.15, 16.9)],
    [(1.38, 94.9), (2.35, 28.6), (1.46, 19.6), (2.35, 46.8), (1.46, 30.7), (2.35, 15.0)],
]


@pytest.mark.parametrize("layers", COATING_DESIGNS)
def test_beyond_45_degrees_where_nothing_is_published_real_designs_are_within_the_range(layers):
    band_nm = (350.0, 700.0)
    cosines = np.cos(np.radians([0.0, 50.0, 60.0, 65.0]))
    s, p = stack_reflectance_at(
        1.0,
        tuple(index for index, _ in layers),
        tuple(thickness for _, thickness in layers),
        1.52,
        np.linspace(*band_nm, 41)[:, None],
        cosines[None, :],
    )
    average = np.mean(0.5 * (s + p), axis=0)
    assert average[0] < 0.007  # a good coating head-on
    one = face(BROADBAND, float(average[0]), band_nm=band_nm)
    in_glass = np.sqrt(1.0 - (1.0 - cosines**2) / 1.52**2)
    assumed, least, most = face_reflectance(one, cosines, in_glass)
    assert np.all(least[1:] < average[1:]) and np.all(average[1:] < most[1:])
    assert assumed == pytest.approx(average, abs=0.013)
