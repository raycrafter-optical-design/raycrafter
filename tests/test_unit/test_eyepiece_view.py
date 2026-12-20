"""The eyepiece view of double stars (#417): ``raycrafter.core.eyepiece_view``,
``raycrafter.core.sky_picture``, ``raycrafter.core.eyepiece_sky`` and
``raycrafter.core.double_stars``.

Checked against known values: the Airy pattern's first dark ring at 1.22 lambda / D, the light
conserved, the 73.5 % dip between two equal stars at the Rayleigh limit, and the long-exposure
blur of the seeing. Then on real telescopes: the eyepiece's numbers, the obstruction's light
and an achromat's colour.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import j1

from raycrafter.core import (
    double_stars,
    eyepiece_view,
    newtonian,
    refractor,
    sky_picture,
)
from raycrafter.core.availability import unavailable_reasons
from raycrafter.core.double_stars import DOUBLE_STARS
from raycrafter.core.eyepiece_sky import compute_eyepiece_view
from raycrafter.core.eyepiece_view import EyepieceSetup, TelescopePupil, telescope_pupil
from raycrafter.core.image_simulation import to_srgb
from raycrafter.core.light_guide import LIGHT_GUIDE_REASON
from raycrafter.core.model import OpticalModel
from raycrafter.core.seeing import ARCSEC_PER_RADIAN, Seeing
from raycrafter.core.sky_picture import SkyPicture, SkyStar, render_stars

WAVELENGTH_NM = 550.0


def perfect_pupil(diameter_mm: float = 200.0, samples: int = 129) -> TelescopePupil:
    """An unobstructed, perfect pupil at one wavelength, all the light through."""
    radius_mm = 0.5 * diameter_mm
    x_mm = np.linspace(-radius_mm, radius_mm, samples)
    inside = np.hypot(*np.meshgrid(x_mm, x_mm)) <= radius_mm
    amplitude = inside / math.sqrt(inside.sum())
    return TelescopePupil(
        setup=EyepieceSetup(100.0, 1.0, 50.0, "test", diameter_mm),
        wavelengths_nm=(WAVELENGTH_NM,),
        x_mm=x_mm,
        y_mm=x_mm.copy(),
        amplitudes=[amplitude],
        errors_waves=[np.zeros_like(amplitude)],
        entrance_pupil_mm=diameter_mm,
        fraction_through=1.0,
        rms_waves=[0.0],
    )


def lambda_over_d_arcsec(pupil: TelescopePupil) -> float:
    return pupil.diffraction_arcsec(WAVELENGTH_NM)


def star(x_arcsec: float = 0.0, y_arcsec: float = 0.0) -> SkyStar:
    return SkyStar("test", x_arcsec, y_arcsec, 0.0, 0.0)


def draw(pupil, stars, width_arcsec, pixels, seeing=None, frame=0) -> SkyPicture:
    """A square picture ``width_arcsec`` across ``pixels``."""
    return render_stars(pupil, stars, width_arcsec / pixels, pixels, pixels, seeing, frame)


def light_of(picture) -> np.ndarray:
    """The light of a one-wavelength picture (its first channel), before normalising."""
    return picture.light[:, :, 0]


# ------------------------------------------------------------------ against known values


@pytest.fixture
def one_wavelength(monkeypatch):
    """Light of one wavelength, as the known values below are for (no band, ``BAND``)."""
    monkeypatch.setattr(sky_picture, "BAND", (1.0,))


def test_the_transform_puts_the_first_dark_ring_at_1_22_lambda_over_d():
    pupil = perfect_pupil()
    wavelength_mm = WAVELENGTH_NM * 1e-6
    radii = np.linspace(1.0, 1.4, 401)  # in lambda / D
    angles = radii * wavelength_mm / pupil.entrance_pupil_mm
    amplitude = sky_picture._pattern_amplitude(
        pupil, pupil.amplitudes[0].astype(complex), wavelength_mm, angles, np.zeros(1)
    )
    assert radii[np.argmin(np.abs(amplitude[0]))] == pytest.approx(1.22, abs=0.002)


def test_a_perfect_star_is_drawn_as_the_airy_pattern(one_wavelength):
    pupil = perfect_pupil()
    scale = lambda_over_d_arcsec(pupil)
    pixels = 201
    picture = draw(pupil, [star()], 4.0 * scale, pixels)
    middle = pixels // 2
    profile = light_of(picture)[middle, middle:]
    radii = np.arange(profile.size) * picture.pixel_arcsec / scale
    argument = math.pi * radii[1:]
    airy = (2.0 * j1(argument) / argument) ** 2
    # The pattern is interpolated from samples 0.2 lambda / D apart (``sky_picture``).
    assert profile[1:] / profile[0] == pytest.approx(airy, abs=0.004)


@pytest.mark.parametrize("pixel_in_lambda_over_d", [0.05, 0.3, 2.0])
def test_light_is_conserved_however_coarse_the_pixels(pixel_in_lambda_over_d):
    pupil = perfect_pupil()
    scale = lambda_over_d_arcsec(pupil)
    pixels = 2 * math.ceil(13.0 / pixel_in_lambda_over_d) + 1  # wider than the star's window
    picture = draw(pupil, [star(0.1 * scale)], pixels * pixel_in_lambda_over_d * scale, pixels)
    total = light_of(picture).sum() * sky_picture.reference_peak(
        pupil, picture.pixel_arcsec
    )  # undo the normalising
    # The Airy pattern holds 98 % to 99 % of its light within 12 lambda / D.
    assert 0.975 < total <= 1.0


def test_white_light_fills_the_dark_ring(monkeypatch):
    pupil = perfect_pupil()
    scale = lambda_over_d_arcsec(pupil)
    ring = SkyStar("test", 0.0, 0.0, 0.0, 0.0)

    def light_at_ring() -> float:
        picture = draw(pupil, [ring], 2.44 * scale * 101 / 100, 101)
        return float(light_of(picture)[50, 100] / light_of(picture)[50, 50])

    white = light_at_ring()
    monkeypatch.setattr(sky_picture, "BAND", (1.0,))
    one_wavelength = light_at_ring()
    assert one_wavelength < 0.003 and 2.0 * one_wavelength < white < 0.02


def test_two_equal_stars_at_the_rayleigh_limit_dip_to_73_5_percent(one_wavelength):
    pupil = perfect_pupil()
    separation = 1.22 * lambda_over_d_arcsec(pupil)
    pixels = 201
    pair = [star(-0.5 * separation), star(0.5 * separation)]
    picture = draw(pupil, pair, 4.0 * separation, pixels)
    row = light_of(picture)[pixels // 2]
    assert row[pixels // 2] / row.max() == pytest.approx(0.735, abs=0.01)


def test_long_exposure_blur_is_the_grades_seeing():
    pupil = perfect_pupil(diameter_mm=500.0, samples=257)
    grade = 4
    night = Seeing(grade, pupil.entrance_pupil_mm, seed=11)
    pixels = 121
    width_arcsec = 12.0
    total = np.zeros((pixels, pixels))
    for second in range(24):  # a second apart, the wind has moved each layer metres on
        path_nm = night.path_nm(pupil.x_mm, pupil.y_mm, float(second))
        instant = TelescopePupil(**{**pupil.__dict__, "errors_waves": [path_nm / WAVELENGTH_NM]})
        total += light_of(draw(instant, [star()], width_arcsec, pixels))
    # The FWHM of the azimuthal mean about the light's centre.
    centres = (np.arange(pixels) - pixels // 2) * width_arcsec / pixels
    x, y = np.meshgrid(centres, -centres)
    middle_x = np.sum(x * total) / total.sum()
    middle_y = np.sum(y * total) / total.sum()
    radius = np.hypot(x - middle_x, y - middle_y).ravel()
    edges = np.arange(0.0, 5.0, 0.1)
    which = np.digitize(radius, edges)
    profile = np.array([total.ravel()[which == n].mean() for n in range(1, edges.size)])
    half = np.argmax(profile < 0.5 * profile[0])
    fwhm = 2.0 * edges[half]
    diffraction = 1.03 * WAVELENGTH_NM * 1e-6 / 500.0 * ARCSEC_PER_RADIAN
    expected = math.hypot(2.5, diffraction)  # grade 4: 2.5"
    assert fwhm == pytest.approx(expected, rel=0.2)


def test_seeing_spreads_a_star_and_the_picture_is_scaled_to_its_blur():
    pupil = perfect_pupil()
    width = 10.0
    sharp = draw(pupil, [star()], width, 101)
    blurred = draw(pupil, [star()], width, 101, Seeing(2, 200.0), frame=0)
    assert sharp.light.max() == pytest.approx(1.0, abs=0.02)

    def spread(picture: SkyPicture) -> float:
        """The share of the light beyond 1 arcsec of the star."""
        light = light_of(picture)
        middle = (np.arange(light.shape[0]) - light.shape[0] // 2) * picture.pixel_arcsec
        far = np.hypot(*np.meshgrid(middle, middle)) > 1.0
        return float(light[far].sum() / light.sum())

    assert spread(sharp) < 0.15 and spread(blurred) > 0.6  # 3.5 arcsec seeing (grade 2)
    # 1 is the long exposure's peak, which a frame's speckles, sharper, may pass.
    assert 0.3 < blurred.light.max() < 4.0


def test_shown_keeps_colour_and_blackens_beyond_the_field():
    light = np.zeros((51, 51, 3))
    light[25, 25, 0] = 50.0  # only red, far brighter than white
    picture = SkyPicture(light, pixel_arcsec=0.2, field_radius_arcsec=10.0)
    shown = picture.shown
    assert shown[25, 25, 0] == pytest.approx(1.0)
    sky = float(to_srgb(np.array(sky_picture.SKY_SHOWN)))
    assert shown[25, 25, 1] == pytest.approx(sky)  # no green: the sky's grey
    assert shown[0, 0] == pytest.approx([sky, sky, sky])
    shrunk = SkyPicture(picture.light, 0.2, field_radius_arcsec=2.0)
    assert shrunk.shown[0, 0].max() == 0.0


# ------------------------------------------------------------------ real telescopes


def model_with(kind: str, **inputs) -> OpticalModel:
    model = OpticalModel(empty=True)
    model.add_instrument(kind, inputs)
    return model


def test_a_bench_with_no_telescope_or_no_eyepiece_has_no_view():
    assert eyepiece_view.eyepiece_view_reason(OpticalModel(empty=True).state) == (
        eyepiece_view.NO_TELESCOPE_REASON
    )
    bare = model_with(newtonian.KIND.name)
    assert eyepiece_view.eyepiece_view_reason(bare.state) == eyepiece_view.NO_EYEPIECE_REASON
    assert telescope_pupil(bare.state).unavailable_reason == eyepiece_view.NO_EYEPIECE_REASON


def test_a_light_guide_has_no_eyepiece_view():
    model = model_with(newtonian.KIND.name, eyepiece="plossl")
    model.set_light_guide(1.0, 0.15)
    state = model.state

    assert eyepiece_view.eyepiece_view_reason(state) == LIGHT_GUIDE_REASON
    assert telescope_pupil(state).unavailable_reason == LIGHT_GUIDE_REASON
    assert compute_eyepiece_view(state, "albireo", None).unavailable_reason == LIGHT_GUIDE_REASON
    assert unavailable_reasons(state)["eyepiece_view"] == LIGHT_GUIDE_REASON


def test_newtonian_eyepiece_numbers_and_obstruction():
    model = model_with(newtonian.KIND.name, eyepiece="plossl", eyepiece_focal_length_mm=10.0)
    setup = eyepiece_view.eyepiece_setup(model.state)
    assert setup.magnification == pytest.approx(100.0)  # 1000 mm / 10 mm
    assert setup.apparent_field_deg == pytest.approx(50.0)
    assert setup.true_field_deg == pytest.approx(0.534, abs=0.002)
    assert setup.aperture_mm == pytest.approx(200.0)
    pupil = telescope_pupil(model.state)
    assert not pupil.unavailable_reason
    assert pupil.entrance_pupil_mm == pytest.approx(200.0)
    # The diagonal and its vanes take a few per cent of the light.
    assert 0.9 < pupil.fraction_through < 0.99
    assert np.sum(pupil.amplitudes[1] ** 2) == pytest.approx(pupil.fraction_through)
    assert setup.corner_lines()[0] == "true field 32′"


def test_an_achromats_red_and_blue_are_out_of_focus():
    model = model_with(refractor.KIND.name, eyepiece="plossl", eyepiece_focal_length_mm=10.0)
    pupil = telescope_pupil(model.state)
    red, green, blue = pupil.rms_waves
    assert green < 0.07
    assert red > 2 * green and blue > 2 * green


# ------------------------------------------------------------------ the double stars


def test_albireos_companion_is_north_east_and_the_right_distance():
    albireo = double_stars.double_star("albireo")
    primary, companion = albireo.sky_stars()
    west = companion.x_arcsec - primary.x_arcsec
    north = companion.y_arcsec - primary.y_arcsec
    assert math.hypot(west, north) == pytest.approx(34.3)
    assert west < 0.0 and north > 0.0  # east is to the left, north up
    assert math.degrees(math.atan2(-west, north)) == pytest.approx(54.0)
    # Centred on the pair.
    assert primary.x_arcsec == pytest.approx(-companion.x_arcsec)


def test_double_double_places_epsilon2s_companion_from_epsilon2():
    target = double_stars.double_star("double_double")
    places = target.offsets_arcsec()
    west, north = places[3][0] - places[2][0], places[3][1] - places[2][1]
    assert math.hypot(west, north) == pytest.approx(2.4)
    assert target.closest_arcsec == pytest.approx(2.1)


def test_every_double_star_is_complete():
    keys = [target.key for target in DOUBLE_STARS]
    assert len(set(keys)) == len(keys)
    assert min(target.closest_arcsec for target in DOUBLE_STARS) < 1.0
    for target in DOUBLE_STARS:
        first = target.components[0]
        assert first.separation_arcsec == 0.0
        assert all(component.magnitude >= first.magnitude for component in target.components)
        assert all(-0.4 < component.b_minus_v < 2.0 for component in target.components)


def test_an_unknown_double_star_is_refused():
    with pytest.raises(ValueError, match="albireo"):
        double_stars.double_star("sirius")


def test_speckles_of_each_wavelength_are_not_each_coloured():
    """Under seeing each colour is one wavelength, whose speckles differ: a white star's
    speckles must not come out red, green and blue, unless the star is really bright (#417)."""
    generator = np.random.default_rng(1)
    light = 0.5 + 0.4 * generator.random((60, 60, 3))  # independent speckle in each colour
    picture = SkyPicture(light, 0.1, field_radius_arcsec=10.0)
    smoothed = SkyPicture(
        light, 0.1, field_radius_arcsec=10.0, colour_smoothing_arcsec=1.0, chromatic_detail=0.0
    )

    def colour_spread(shown: np.ndarray) -> float:
        middle = shown[20:40, 20:40]
        return float(np.mean(middle.max(axis=2) - middle.min(axis=2)))

    assert colour_spread(smoothed.shown) < 0.2 * colour_spread(picture.shown)


def test_a_stars_own_colour_is_kept_and_speckle_colour_only_on_really_bright_stars():
    model = model_with("newtonian", eyepiece="plossl", eyepiece_focal_length_mm=10.0)
    pupil = telescope_pupil(model.state)
    blue = SkyStar("blue", 0.0, 0.0, 5.1, -0.09)  # Albireo B
    picture = draw(pupil, [blue], 20.0, 81, Seeing(5, 200.0))
    red, _, bright_blue = picture.shown[40, 40]
    assert bright_blue > 1.1 * red  # still blue, faint as it is
    assert picture.chromatic_detail == 0.0
    vega = SkyStar("vega", 0.0, 0.0, 0.03, 0.0)
    assert draw(pupil, [vega], 20.0, 81, Seeing(5, 200.0)).chromatic_detail > 0.9


def test_an_extended_object_is_blurred_with_its_light_kept():
    pupil = perfect_pupil()
    pixel = 0.2
    places = (np.arange(121) - 60) * pixel
    disc = (np.hypot(*np.meshgrid(places, places)) < 5.0).astype(float)[..., None]
    sharp = sky_picture.render_object(pupil, disc, pixel)
    blurred = sky_picture.render_object(pupil, disc, pixel, Seeing(3, 200.0), frame=0)
    for picture in (sharp, blurred):
        assert picture.light.sum() == pytest.approx(disc.sum(), rel=0.03)
    # The seeing softens the disc's edge: light falls beyond it.
    beyond = np.hypot(*np.meshgrid(places, places)) > 6.0
    assert blurred.light[beyond].sum() > 5.0 * sharp.light[beyond].sum()
