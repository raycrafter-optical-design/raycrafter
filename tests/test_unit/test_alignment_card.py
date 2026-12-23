"""The alignment card (#448): a beam's light on a card held at a chosen plane.

The physics check is a 6 mm beam through an afocal relay of two paraxial lenses (f 50 and
100 mm, 2x): on the card behind it the beam is 12 mm across (D4-sigma of an even disc is its
full diameter), and a Gaussian beam of fill factor 0.4 (its 1/e^2 diameter 2.4 mm, cut far
out in its wings) is 2 x 2.4 = 4.8 mm, its D4-sigma being its 1/e^2 diameter. The card has a
fixed size, as a real one does (Rob, 261221).
"""

import math

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core.alignment_card import (
    CARD_HALF_WIDTH_MM,
    EVALUATION_PLANE,
    PIXELS,
    card_planes,
    compute_alignment_card,
    default_card_plane,
)
from raycrafter.core.beam_profile import gaussian_intensity
from raycrafter.core.evaluation_plane import set_evaluation_plane
from raycrafter.core.footprint_diagram import IMAGE_PLANE
from raycrafter.core.light_guide import set_light_guide
from raycrafter.core.state import DEFAULT_WAVELENGTH_NM, OpticalState

BEAM_MM = 6.0
MAGNIFICATION = 2.0


def relay(profile: str = "uniform", fill_factor: float = 1.0) -> OpticalState:
    """A 6 mm beam through a 2x afocal relay of paraxial lenses (f 50 then 100 mm)."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(50.0, 100.0, diameter_mm=25.4)
    bench.add_paraxial_lens(100.0, 250.0, diameter_mm=50.8)
    bench.set_field(0, diameter_mm=BEAM_MM)
    bench.set_beam_profile(profile, fill_factor)
    bench.set_image_z(400.0)
    return bench._state(None)


def test_an_even_beam_is_magnified_by_the_relay():
    result = compute_alignment_card(relay())
    assert result.plane.key == IMAGE_PLANE
    assert result.diameter_x_mm == pytest.approx(MAGNIFICATION * BEAM_MM, rel=1e-3)
    assert result.diameter_y_mm == pytest.approx(MAGNIFICATION * BEAM_MM, rel=1e-3)
    assert result.centre_mm == pytest.approx((0.0, 0.0), abs=1e-9)


def test_a_gaussian_beams_d4_sigma_is_its_magnified_one_over_e_squared_diameter():
    fill_factor = 0.4
    result = compute_alignment_card(relay("gaussian", fill_factor))
    expected_mm = MAGNIFICATION * fill_factor * BEAM_MM
    assert result.diameter_x_mm == pytest.approx(expected_mm, rel=1e-3)


def test_a_gaussian_beam_is_drawn_with_its_true_profile():
    # Fill factor 1: on the card the 1/e^2 radius is 6 mm (2 x 6 mm / 2), cut there.
    result = compute_alignment_card(relay("gaussian", 1.0))
    picture = result.lights[0].irradiance
    pixel_mm = 2 * CARD_HALF_WIDTH_MM / picture.shape[0]
    rows, columns = np.indices(picture.shape)
    centre = (picture.shape[0] - 1) / 2
    radius_squared = ((rows - centre) ** 2 + (columns - centre) ** 2) * pixel_mm**2
    true = np.exp(-2 * radius_squared / 6.0**2)
    within = radius_squared < 4.0**2  # clear of the cut edge, which the smoothing softens
    scale = (picture[within] * true[within]).sum() / (true[within] ** 2).sum()
    assert np.abs(picture[within] - scale * true[within]).max() < 0.02 * scale


def test_an_even_beam_is_flat():
    even = compute_alignment_card(relay()).lights[0].irradiance
    centre = even.shape[0] // 2
    # Across the middle of the 12 mm disc (pixels of 0.1 mm), within 3 %.
    across = even[centre, centre - 40 : centre + 41]
    assert across.min() > 0.97 * across.max()


def test_the_light_is_centred_on_the_card():
    picture = compute_alignment_card(relay("gaussian", 1.0)).lights[0].irradiance
    rows, columns = np.indices(picture.shape)
    total = picture.sum()
    centre = (picture.shape[0] - 1) / 2
    assert (rows * picture).sum() / total == pytest.approx(centre, abs=0.05)
    assert (columns * picture).sum() / total == pytest.approx(centre, abs=0.05)


def test_the_card_does_not_scale_with_the_beam():
    state = relay()
    behind = compute_alignment_card(state)  # the 12 mm beam behind the relay
    first_lens = next(plane for plane in card_planes(state) if plane.key != IMAGE_PLANE)
    in_front = compute_alignment_card(state, first_lens.key)  # the 6 mm beam going in
    pixel_mm = 2 * CARD_HALF_WIDTH_MM / PIXELS
    for result, diameter_mm in ((behind, 12.0), (in_front, BEAM_MM)):
        picture = result.lights[0].irradiance
        assert picture.shape == (PIXELS, PIXELS)
        lit_across = (picture[PIXELS // 2] > 0.5 * picture.max()).sum() * pixel_mm
        assert lit_across == pytest.approx(diameter_mm, abs=3 * pixel_mm)


def test_a_beam_wider_than_the_card_spills_off_it():
    state = relay()
    state.fields[0].diameter_mm = 20.0  # 40 mm behind the relay, on a 32 mm card
    result = compute_alignment_card(state)
    picture = result.lights[0].irradiance
    assert result.diameter_x_mm == pytest.approx(40.0, rel=1e-3)  # measured on every ray
    assert picture[PIXELS // 2, 0] > 0.9 * picture.max()  # lit out to the card's edge


def test_the_planes_are_the_image_the_evaluation_plane_and_every_surface():
    state = relay()
    keys = [plane.key for plane in card_planes(state)]
    assert keys[0] == IMAGE_PLANE
    assert EVALUATION_PLANE not in keys
    assert len(keys) == 3  # the image and the two lenses
    assert default_card_plane(state).key == IMAGE_PLANE
    set_evaluation_plane(state, 300.0)
    keys = [plane.key for plane in card_planes(state)]
    assert keys[1] == EVALUATION_PLANE
    assert default_card_plane(state).key == EVALUATION_PLANE


def test_the_card_at_the_evaluation_plane_is_there():
    state = relay()
    set_evaluation_plane(state, 300.0)
    result = compute_alignment_card(state, EVALUATION_PLANE)
    assert result.z_mm == pytest.approx(300.0)
    assert result.diameter_x_mm == pytest.approx(MAGNIFICATION * BEAM_MM, rel=1e-3)


def test_between_the_lenses_the_beam_is_converging():
    state = relay()
    first_lens = next(plane for plane in card_planes(state) if plane.key != IMAGE_PLANE)
    second_lens = card_planes(state)[-1]
    at_first = compute_alignment_card(state, first_lens.key)
    at_second = compute_alignment_card(state, second_lens.key)
    assert at_first.diameter_x_mm == pytest.approx(BEAM_MM, rel=1e-3)
    # The second lens is 150 mm behind the first, 100 mm past its focus: 6 x 100 / 50 = 12 mm.
    assert at_second.diameter_x_mm == pytest.approx(12.0, rel=1e-3)


def test_an_unknown_plane_is_refused():
    with pytest.raises(ValueError, match="no card plane"):
        compute_alignment_card(relay(), "nowhere")


def test_a_focusing_beam_closes_to_its_gaussian_waist_at_its_focus():
    """At the focus the rays meet in a point; the card shows the beam's diffraction-limited
    waist, 2 w0 = 4 f lambda / (pi D) across (#448)."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 100.0)
    bench.set_field(0, diameter_mm=BEAM_MM)
    bench.set_image_z(200.0)  # the focus
    at_focus = compute_alignment_card(bench._state(None))
    wavelength_mm = DEFAULT_WAVELENGTH_NM * 1e-6
    waist_diameter_mm = 4.0 * 100.0 * wavelength_mm / (math.pi * BEAM_MM)
    assert at_focus.diameter_x_mm == pytest.approx(waist_diameter_mm, rel=1e-3)
    assert at_focus.diameter_y_mm == pytest.approx(waist_diameter_mm, rel=1e-3)
    picture = at_focus.lights[0].irradiance
    brightest = np.unravel_index(picture.argmax(), picture.shape)
    assert brightest == (PIXELS // 2, PIXELS // 2)  # a dot in the middle of the card
    assert (picture > 0.1).sum() < 25  # a few pixels of 0.1 mm
    bench.set_image_z(250.0)  # half the focal length past it: half the beam
    past_focus = compute_alignment_card(bench._state(None))
    assert past_focus.diameter_x_mm == pytest.approx(BEAM_MM / 2, rel=1e-3)


def fibre(diameter_mm: float, image_z_mm: float) -> OpticalState:
    """A light guide's end (NA 0.1) 50 mm in front of a paraxial lens of f 50 mm, the card
    ``image_z_mm`` behind the source."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(50.0, 100.0)
    state = bench._state(None)
    set_light_guide(state, diameter_mm=diameter_mm, numerical_aperture=0.1)
    state.image_z = image_z_mm
    return state


@pytest.mark.parametrize("core_mm", [0.5, 2.0])
def test_a_light_guides_core_is_round_on_the_card_and_widens_both_ways(core_mm):
    # Collimated by the lens. 150 mm behind it, the beam of a point h off the axis is centred
    # 2h the other side (it crossed the axis at the lens's back focus, 50 mm behind it). The
    # core's points, even over radius r, so spread the beams by sigma r along x and along y,
    # which adds in quadrature to one point's own D4-sigma b: sqrt(b^2 + (4 r)^2).
    point = compute_alignment_card(fibre(0.001, 250.0)).diameter_x_mm
    expected_mm = math.hypot(point, 4 * core_mm / 2)
    result = compute_alignment_card(fibre(core_mm, 250.0))
    assert result.diameter_x_mm == pytest.approx(expected_mm, rel=0.01)
    assert result.diameter_y_mm == pytest.approx(expected_mm, rel=0.01)


def test_a_light_guides_core_imaged_is_a_disc_not_dots():
    # The source 100 mm in front of the lens of f 50: imaged 1:1, 100 mm behind it.
    state = fibre(4.0, 0.0)
    state.source_z = 0.0
    state.image_z = 200.0
    result = compute_alignment_card(state)
    assert result.diameter_x_mm == pytest.approx(4.0, rel=0.05)  # D4-sigma of an even disc
    picture = result.lights[0].irradiance
    middle = PIXELS // 2
    inside = picture[middle - 12 : middle + 13, middle - 12 : middle + 13]  # 2.5 mm square
    assert inside.min() > 0.6 * inside.max()  # no dark gaps between the core's points


def test_a_bare_fibre_draws_its_smooth_round_cone_not_a_spiral():
    """Rob's case (#448): a 0.2 mm core of NA 0.22, the card 22 mm from its end. Tracing 100
    points over the core drew a sunflower spiral and read 8.1 x 8.3 mm. The core's centre is
    now traced once and spread over the core's image: the picture is the true profile (the
    guide's Gaussian over sin(theta), cut at the NA, on a flat card), and round."""
    numerical_aperture, distance_mm = 0.22, 22.0
    state = Bench(empty=True)._state(None)
    set_light_guide(state, diameter_mm=0.2, numerical_aperture=numerical_aperture)
    state.image_z = state.source_z + distance_mm
    card = compute_alignment_card(state)
    picture = card.lights[0].irradiance / card.lights[0].irradiance.max()

    pixel_mm = 2.0 * CARD_HALF_WIDTH_MM / PIXELS
    across = (np.arange(PIXELS) - PIXELS // 2) * pixel_mm
    x_mm, y_mm = np.meshgrid(across, across)
    sine = np.hypot(x_mm, y_mm) / np.hypot(distance_mm, np.hypot(x_mm, y_mm))
    # A ray at sin(theta) = s lands at L tan(theta); per area of the card, (1 - s^2)^2.
    true = np.where(
        sine <= numerical_aperture,
        gaussian_intensity((sine / numerical_aperture) ** 2, state.gaussian_fill_factor)
        * (1.0 - sine**2) ** 2,
        0.0,
    )
    true /= true.max()
    # Out to 0.9 of the NA: the smoothing rounds off the cut edge itself.
    within = sine < 0.9 * numerical_aperture
    assert np.abs(picture - true)[within].max() < 0.02
    true_d4_mm = 4.0 * math.sqrt((true * x_mm**2).sum() / true.sum())
    assert card.diameter_x_mm == pytest.approx(true_d4_mm, rel=0.01)
    assert card.diameter_y_mm == pytest.approx(card.diameter_x_mm, rel=0.01)


def test_a_gaussian_beam_through_its_focus_follows_the_gaussian_beam_law():
    """Past its focus a Gaussian beam is w(z) = w0 sqrt(1 + (z / zR)^2), zR = pi w0^2 / lambda:
    at one Rayleigh range sqrt(2) times its waist (#448)."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 100.0)
    bench.set_field(0, diameter_mm=BEAM_MM)
    bench.set_beam_profile("gaussian", 0.5)
    bench.set_image_z(200.0)
    at_focus = compute_alignment_card(bench._state(None)).diameter_x_mm
    # Its 1/e^2 diameter is 0.5 x 6 = 3 mm (a little less, cut in its far wings): 2 w0 is
    # 4 f lambda / (pi D).
    expected_mm = 4.0 * 100.0 * DEFAULT_WAVELENGTH_NM * 1e-6 / (math.pi * 0.5 * BEAM_MM)
    assert at_focus == pytest.approx(expected_mm, rel=0.03)
    waist_mm = at_focus / 2.0
    rayleigh_mm = math.pi * waist_mm**2 / (DEFAULT_WAVELENGTH_NM * 1e-6)
    for distance_mm, factor in ((rayleigh_mm, math.sqrt(2.0)), (3 * rayleigh_mm, math.sqrt(10.0))):
        bench.set_image_z(200.0 + distance_mm)
        width = compute_alignment_card(bench._state(None)).diameter_x_mm
        assert width == pytest.approx(factor * at_focus, rel=0.01)


@pytest.mark.parametrize("lens", ["ideal", "LA1951-A"])
def test_a_beam_starting_in_water_focuses_to_the_same_waist_in_air(lens):
    """The same beam and lens with the source in water. The beam's angular spread there is
    lambda / (4 pi n sigma), n times smaller, and going into air at the lens (the flat face of
    the real one) makes it n times larger again, so the waist in air is the same. An ideal
    lens in water has to do as the real one does (#521)."""
    bench = Bench(empty=True)
    if lens == "ideal":
        bench.add_paraxial_lens(100.0, 100.0)
        bench.set_field(0, diameter_mm=BEAM_MM)
        bench.set_image_z(200.0)
    else:
        bench.add_lens(lens)
        bench.flip_lens(0)
        bench.set_field(0, diameter_mm=1.0)
        bench.autofocus()
    in_air = compute_alignment_card(bench._state(None)).diameter_x_mm
    state = bench._state(None)
    state.source_medium = "water"
    assert compute_alignment_card(state).diameter_x_mm == pytest.approx(in_air, rel=1e-3)


@pytest.mark.parametrize("past_focus_mm", [0.0, 1.5])
def test_the_faint_halo_of_strong_spherical_aberration_is_smooth_not_dots(past_focus_mm):
    """A plano-convex lens the wrong way round, filled (LA1951-A, flat side to a 20 mm beam):
    round the bright core, few rays fall in the halo. Smoothed by the spacing of the core's
    rays, each showed as a dot (122 and 206 local peaks); sparse rays are now smoothed more
    (#448)."""
    from scipy.ndimage import maximum_filter

    bench = Bench(empty=True)
    bench.add_lens("LA1951-A")
    bench.flip_lens(0)
    bench.set_field(0, diameter_mm=20.0)
    bench.set_image_z(bench.autofocus() + past_focus_mm)
    picture = compute_alignment_card(bench._state(None)).lights[0].irradiance
    faint = (picture > 1e-3) & (picture < 0.05)
    peaks = (picture == maximum_filter(picture, size=5)) & faint
    assert peaks.sum() < 20


def test_sparse_rays_are_smoothed_more_but_the_light_is_kept():
    """The smoothing of sparse rays moves light about but neither adds nor loses any."""
    bench = Bench(empty=True)
    bench.add_lens("LA1951-A")
    bench.flip_lens(0)
    bench.set_field(0, diameter_mm=20.0)
    bench.set_image_z(bench.autofocus())
    state = bench._state(None)
    from raycrafter.core.alignment_card import _irradiance
    from raycrafter.core.field_sweep import trace_to_surface

    light = trace_to_surface(state, None, state.fields, area_rays=3000, rim_rays=0)[0][0]
    picture = _irradiance(light, light.x.size)
    assert picture.sum() == pytest.approx(light.weight.sum(), rel=1e-3)
