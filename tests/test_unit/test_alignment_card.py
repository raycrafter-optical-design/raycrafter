"""The alignment card (#448): a beam's light on a card held at a chosen plane.

The physics check is a 6 mm beam through an afocal relay of two paraxial lenses (f 50 and
100 mm, 2x): on the card behind it the beam is 12 mm across (D4-sigma of an even disc is its
full diameter), and a Gaussian beam of fill factor 0.4 (its 1/e^2 diameter 2.4 mm, cut far
out in its wings) is 2 x 2.4 = 4.8 mm, its D4-sigma being its 1/e^2 diameter.
"""

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core.alignment_card import (
    EVALUATION_PLANE,
    card_planes,
    compute_alignment_card,
    default_card_plane,
    ring_spacing_for,
)
from raycrafter.core.evaluation_plane import set_evaluation_plane
from raycrafter.core.footprint_diagram import IMAGE_PLANE
from raycrafter.core.state import OpticalState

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
    pixel_mm = 2 * result.half_width_mm / picture.shape[0]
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
    # Across the middle of the 12 mm disc (pixels of 0.1 mm on a 20 mm card), within 3 %.
    across = even[centre, centre - 40 : centre + 41]
    assert across.min() > 0.97 * across.max()


def test_the_light_is_centred_on_the_card():
    picture = compute_alignment_card(relay("gaussian", 1.0)).lights[0].irradiance
    rows, columns = np.indices(picture.shape)
    total = picture.sum()
    centre = (picture.shape[0] - 1) / 2
    assert (rows * picture).sum() / total == pytest.approx(centre, abs=0.05)
    assert (columns * picture).sum() / total == pytest.approx(centre, abs=0.05)


def test_the_card_holds_the_beam_inside_its_rings():
    result = compute_alignment_card(relay())
    assert result.half_width_mm == pytest.approx(5 * result.ring_spacing_mm)
    assert result.half_width_mm > MAGNIFICATION * BEAM_MM / 2


@pytest.mark.parametrize(
    ("reach_mm", "spacing_mm"),
    [(6.0, 2.0), (3.9, 1.0), (4.1, 2.0), (0.03, 0.01), (30.0, 10.0), (0.0, 0.01)],
)
def test_rings_step_by_one_two_five(reach_mm, spacing_mm):
    assert ring_spacing_for(reach_mm) == pytest.approx(spacing_mm)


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


def test_a_focusing_beam_closes_to_a_spot_at_its_focus():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 100.0)
    bench.set_field(0, diameter_mm=BEAM_MM)
    bench.set_image_z(200.0)  # the focus
    at_focus = compute_alignment_card(bench._state(None))
    assert at_focus.diameter_x_mm < 1e-3
    assert at_focus.ring_spacing_mm == pytest.approx(0.01)  # a dot, not a card zoomed on it
    bench.set_image_z(250.0)  # half the focal length past it: half the beam
    past_focus = compute_alignment_card(bench._state(None))
    assert past_focus.diameter_x_mm == pytest.approx(BEAM_MM / 2, rel=1e-3)
